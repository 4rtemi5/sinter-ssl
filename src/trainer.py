# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Sinter-SSL training initialization, epoch loop, checkpointing, and local Trackio logging."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import math
import os
import pickle
import shutil
import time
import traceback
from functools import partial

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.97")

import datasets
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.core import FrozenDict
from flax.jax_utils import prefetch_to_device, replicate, unreplicate
from tqdm import tqdm

from src.augmentations import batched_augment, batched_augment_multicrop
from src.checkpointing import (
    MODEL_CLASSES,
    build_model_from_config,
    ema_companion_path,
    load_checkpoint,
    load_checkpoint_metadata,
    save_checkpoint,
)
from src.dataset import (
    get_num_batches,
    get_sample_batch,
    load_dataset,
    print_batch_summary,
    save_numpy_batch,
    trim_host_malloc,
)
from src.online_eval import data_iterator, eval_model, eval_test_sets
from src.plotting_utils import plot_pca_subset_snapshot
from src.step import (
    SpikeGuardTrip,
    effective_image_variants,
    loss_options_from_config,
    pmap_augment_and_prepare,
    pmap_augment_and_prepare_mcrop,
    spike_breaker_tripped,
    update_step,
)
from src.tracking import (
    backfill_epoch_traces_from_metrics,
    finish_tracker,
    init_tracker,
    log_metrics,
    log_trace_only,
    make_image,
    make_trace,
    save_files,
)
from src.training_utils import (
    LossScale,
    adam_with_update_rms_clip,
    clip_ssl_and_probe_by_global_norm,
    create_weight_decay_mask,
    standardize_kernels,
)

jax.config.update("jax_default_matmul_precision", "tensorfloat32")
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")


def _normalize_pytree_containers(node):
    """Recursively convert ``FrozenDict`` mappings to plain ``dict`` for treedef parity."""
    if isinstance(node, (FrozenDict, dict)):
        return {k: _normalize_pytree_containers(v) for k, v in node.items()}
    if isinstance(node, tuple) and hasattr(node, "_fields"):
        return type(node)(*(_normalize_pytree_containers(v) for v in node))
    if isinstance(node, tuple):
        return tuple(_normalize_pytree_containers(v) for v in node)
    if isinstance(node, list):
        return [_normalize_pytree_containers(v) for v in node]
    return node


def _pytrees_compatible(candidate, reference) -> bool:
    """Return True if ``candidate`` matches ``reference`` pytree structure and leaf shapes."""
    if candidate is None:
        return False
    cand_leaves, cand_treedef = jax.tree_util.tree_flatten(
        _normalize_pytree_containers(candidate)
    )
    ref_leaves, ref_treedef = jax.tree_util.tree_flatten(
        _normalize_pytree_containers(reference)
    )
    if cand_treedef != ref_treedef or len(cand_leaves) != len(ref_leaves):
        return False
    return all(
        np.asarray(c).shape == np.asarray(r).shape
        for c, r in zip(cand_leaves, ref_leaves)
    )


def _align_opt_state_empty_slots(candidate, reference):
    """Align stateless ``optax.EmptyState`` chain slots when clip transforms are toggled on resume."""
    if candidate is None or _pytrees_compatible(candidate, reference):
        return candidate
    cand_norm = _normalize_pytree_containers(candidate)
    if not isinstance(cand_norm, tuple) or not isinstance(reference, tuple):
        return candidate
    cand_stateful = [s for s in cand_norm if not isinstance(s, optax.EmptyState)]
    ref_stateful = [s for s in reference if not isinstance(s, optax.EmptyState)]
    if len(cand_stateful) != len(ref_stateful) or not cand_stateful:
        return candidate
    if not all(
        _pytrees_compatible(c_s, r_s)
        for c_s, r_s in zip(cand_stateful, ref_stateful)
    ):
        return candidate
    it = iter(cand_stateful)
    return tuple(
        optax.EmptyState() if isinstance(r_slot, optax.EmptyState) else next(it)
        for r_slot in reference
    )


def _resolve_effective_resume_epoch(
    config,
    train_state: dict | None,
    meta: dict | None,
) -> int:
    """Resolve completed epoch offset on resume (explicit ``resume_epoch`` or checkpoint auto-infer).

    When ``resume_epoch == 0`` (default), infers ``ckpt_ep`` from ``train_state['epoch']``
    or ``meta['epoch']``. Pass ``resume_epoch < 0`` (e.g. ``-1``) to warm-start from epoch 0.
    """
    explicit_ep = int(getattr(config, "resume_epoch", 0) or 0)
    if not getattr(config, "resume_from", ""):
        return max(0, explicit_ep)
    if explicit_ep < 0:
        return 0
    if explicit_ep > 0:
        return explicit_ep
    ckpt_ep = None
    if isinstance(train_state, dict) and train_state.get("epoch") is not None:
        ckpt_ep = int(train_state["epoch"])
    elif isinstance(meta, dict) and meta.get("epoch") is not None:
        ckpt_ep = int(meta["epoch"])
    if ckpt_ep is not None and ckpt_ep > 0:
        return ckpt_ep
    return 0


def _mask_labels_deterministic(
    images: np.ndarray, labels: np.ndarray, frac: float, seed: int
) -> np.ndarray:
    """Deterministically mask a fixed subset of images to label -1 across epochs."""
    if frac >= 1.0:
        return labels
    if frac <= 0.0:
        return np.full_like(labels, -1)
    flat_imgs = np.ascontiguousarray(images.reshape(images.shape[0], -1))
    flat_lbls = labels.reshape(-1)
    seed_bytes = int(seed).to_bytes(8, byteorder="little", signed=True)
    thresh = int(round(float(frac) * float(0x100000000)))
    keep = np.empty(flat_lbls.shape[0], dtype=bool)
    for i in range(flat_lbls.shape[0]):
        lbl_val = int(flat_lbls[i])
        if lbl_val < 0:
            keep[i] = False
            continue
        h = hashlib.blake2b(digest_size=8, person=seed_bytes[:8])
        h.update(flat_imgs[i].data)
        h.update(lbl_val.to_bytes(8, byteorder="little", signed=True))
        u32 = int.from_bytes(h.digest()[:4], byteorder="little", signed=False)
        keep[i] = u32 < thresh
    return np.where(keep.reshape(labels.shape), labels, -1).astype(labels.dtype)


def _eval_warmup_cosine_lr(
    step_idx: int,
    init_lr: float,
    peak_lr: float,
    warmup_steps: int,
    decay_steps: int,
    end_lr: float,
) -> float:
    """Pure-Python replica of ``optax.warmup_cosine_decay_schedule`` for zero-dispatch telemetry."""
    if warmup_steps > 0 and step_idx < warmup_steps:
        return init_lr + (peak_lr - init_lr) * (float(step_idx) / float(warmup_steps))
    cosine_steps = max(int(decay_steps) - int(warmup_steps), 1)
    prog = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(cosine_steps)))
    return end_lr + 0.5 * (peak_lr - end_lr) * (1.0 + math.cos(math.pi * prog))


def init_training(config, lr_scheduler_override=None):
    _raw_gc = getattr(config, "grad_clip_norm", 0.0)
    _raw_sgc = getattr(config, "ssl_grad_clip_norm", 0.0)
    _raw_ar = getattr(config, "adam_max_update_rms", 0.0)
    _raw_dpr_ep = getattr(config, "vit_drop_path_ramp_epochs", 20)
    grad_clip = 0.0 if _raw_gc is None else float(_raw_gc)
    ssl_grad_clip = 0.0 if _raw_sgc is None else float(_raw_sgc)
    adam_max_rms = 0.0 if _raw_ar is None else float(_raw_ar)
    dp_ramp_ep = 20 if _raw_dpr_ep is None else int(_raw_dpr_ep)
    if not math.isfinite(grad_clip) or grad_clip < 0.0:
        raise ValueError(f"grad_clip_norm must be finite and >= 0, got {grad_clip}.")
    if not math.isfinite(ssl_grad_clip) or ssl_grad_clip < 0.0:
        raise ValueError(
            f"ssl_grad_clip_norm must be finite and >= 0, got {ssl_grad_clip}."
        )
    if not math.isfinite(adam_max_rms) or adam_max_rms < 0.0:
        raise ValueError(
            f"adam_max_update_rms must be finite and >= 0, got {adam_max_rms}."
        )
    if dp_ramp_ep < 0:
        raise ValueError(
            f"vit_drop_path_ramp_epochs must be >= 0, got {dp_ramp_ep}."
        )

    if jax.process_index() == 0:
        print("Initializing Training...")

    model = build_model_from_config(config)

    _resume_vars = None
    _resume_opt_candidate = None
    _resume_train_state: dict = {}
    _resume_meta = None
    effective_resume_epoch = max(0, int(getattr(config, "resume_epoch", 0) or 0))
    if config.resume_from:
        _resume_vars, _resume_meta = load_checkpoint(config.resume_from)
        if isinstance(_resume_meta, dict) and _resume_meta.get("is_ema"):
            print(
                f"[WARNING] resume_from={config.resume_from!r} is an EMA weights-only "
                f"checkpoint (no opt_state/train_state); optimizer will re-initialize."
            )
        if isinstance(_resume_vars.get("train_state"), dict):
            _resume_train_state = dict(_resume_vars["train_state"])
        effective_resume_epoch = _resolve_effective_resume_epoch(
            config, _resume_train_state, _resume_meta
        )

    _train_shuffle_seed = (
        int(config.seed) + effective_resume_epoch if effective_resume_epoch > 0 else None
    )

    print("Building Training Dataset...")
    train_ds = load_dataset(
        split="train",
        dataset=config.dataset,
        img_size=config.img_size,
        base_size=config.base_size,
        batch_size=config.batch_size,
        augs=config.augs,
        force_rebuild_cache=config.rebuild_cache,
        seed=config.seed,
        label_fraction=float(getattr(config, "label_fraction", 1.0)),
        shuffle_seed=_train_shuffle_seed,
        preserve_aspect_canvas=int(getattr(config, "preserve_aspect_canvas", 0)),
        use_bbox_crop=bool(getattr(config, "use_bbox_crop", False)),
    )

    print("Building Test Dataset...")
    test_ds = load_dataset(
        split="test",
        dataset=config.dataset,
        img_size=config.img_size,
        base_size=config.base_size,
        batch_size=config.batch_size,
        augs=None,
        force_rebuild_cache=config.rebuild_cache,
        seed=config.seed,
        use_bbox_crop=bool(getattr(config, "use_bbox_crop", False)),
    )
    print()
    num_train_batches = get_num_batches(train_ds, config, "train")
    print(f"Number of training batches: {num_train_batches}")
    print_batch_summary(train_ds)
    print()

    sample_batch = get_sample_batch(train_ds)

    rng_key = jax.random.PRNGKey(config.seed)
    rng_key, params_key, dropout_init_key = jax.random.split(rng_key, 3)

    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev):
        if config.multi_crop:
            sample_g, _sample_l = batched_augment_multicrop(
                sample_batch["images"],
                rng_key,
                config.augs,
                config.n_global_crops,
                config.n_local_crops,
                config.img_size,
                config.local_crop_size,
                valid_hw=sample_batch.get("valid_hw"),
            )
            augmented_sample = sample_g
        else:
            augmented_sample = batched_augment(
                sample_batch["images"],
                rng_key,
                config.augs,
                effective_image_variants(config),
                config.img_size,
                valid_hw=sample_batch.get("valid_hw"),
            )
    augmented_sample = augmented_sample.reshape(-1, *augmented_sample.shape[2:])
    save_numpy_batch(
        augmented_sample,
        output_dir=os.path.join(config.output_dir, "train_images") + "/",
    )
    save_numpy_batch(
        get_sample_batch(test_ds)["images"],
        output_dir=os.path.join(config.output_dir, "test_images") + "/",
    )

    datasets.utils.logging.set_verbosity_error()
    datasets.disable_progress_bar()

    init_hw = config.img_size or sample_batch["images"].shape[1]
    init_fn = partial(model.init, train=True)
    init_rngs = {"params": params_key, "dropout": dropout_init_key}
    with jax.default_device(cpu_dev):
        dummy_input = jnp.ones(
            (1, init_hw, init_hw, sample_batch["images"].shape[-1]),
            dtype=jnp.float32,
        )
        variables = jax.jit(init_fn)(init_rngs, dummy_input)
    params = variables["params"]
    batch_stats = variables.get("batch_stats", {})
    print("Initialized model on a single device (CPU).")

    if _resume_vars is not None:
        cand_params = _resume_vars.get("params")
        cand_bs = _resume_vars.get("batch_stats", {})
        if not _pytrees_compatible(cand_params, params) or not _pytrees_compatible(
            cand_bs, batch_stats
        ):
            ckpt_arch = (_resume_meta or {}).get("arch", "unknown")
            ckpt_emb = (_resume_meta or {}).get("emb_dims", "unknown")
            raise ValueError(
                f"Checkpoint {config.resume_from!r} (arch={ckpt_arch}, emb_dims={ckpt_emb}) "
                f"is incompatible with initialized model (arch={config.arch}, emb_dims={config.emb_dims})."
            )
        params = jax.tree.map(
            lambda r, c: jax.device_put(
                jnp.asarray(c, dtype=np.asarray(r).dtype), cpu_dev
            ),
            params,
            _normalize_pytree_containers(cand_params),
        )
        batch_stats = jax.tree.map(
            lambda r, c: jax.device_put(
                jnp.asarray(c, dtype=np.asarray(r).dtype), cpu_dev
            ),
            batch_stats,
            _normalize_pytree_containers(cand_bs),
        )
        _resume_opt_candidate = _resume_vars.get("opt_state")
        del _resume_vars, cand_params, cand_bs

    max_s_init = int(getattr(config, "max_steps_per_epoch", 0) or 0)
    eff_train_batches = (
        min(num_train_batches, max_s_init)
        if max_s_init > 0
        else num_train_batches
    )
    warmup_steps = config.warmup_epochs * eff_train_batches
    total_steps_classifier = config.epochs * eff_train_batches

    if lr_scheduler_override is not None:
        base_lr_scheduler = lr_scheduler_override
    else:
        min_lr_ratio = float(getattr(config, "min_lr_ratio", 0.01))
        end_lr = min(float(config.lr), max(0.0, min_lr_ratio * float(config.lr)))
        init_lr = min(1e-6, float(config.lr))
        base_lr_scheduler = optax.warmup_cosine_decay_schedule(
            init_value=init_lr,
            peak_value=float(config.lr),
            warmup_steps=warmup_steps,
            decay_steps=max(total_steps_classifier, warmup_steps + 1),
            end_value=end_lr,
        )

    def _build_optimizer(lr_fn, debug_wd: bool = False):
        transforms = []
        if ssl_grad_clip > 0.0:
            transforms.append(
                clip_ssl_and_probe_by_global_norm(
                    probe_max_norm=grad_clip,
                    ssl_max_norm=ssl_grad_clip,
                )
            )
        elif grad_clip > 0.0:
            transforms.append(optax.clip_by_global_norm(grad_clip))
        if config.weight_decay > 0.0:
            weight_decay_mask = create_weight_decay_mask(params, debug=debug_wd)
            transforms.append(
                optax.add_decayed_weights(config.weight_decay, mask=weight_decay_mask)
            )
        if adam_max_rms > 0.0:
            transforms.append(
                adam_with_update_rms_clip(
                    learning_rate=lr_fn, max_update_rms=adam_max_rms
                )
            )
        else:
            transforms.append(optax.adam(learning_rate=lr_fn))
        return optax.chain(*transforms)

    restored_opt_state = False
    loss_scale = LossScale(is_on=config.compute_dtype == "float16")

    if config.resume_from:
        unshifted_optimizer = _build_optimizer(base_lr_scheduler, debug_wd=False)
        with jax.default_device(cpu_dev):
            fresh_opt_state = jax.jit(unshifted_optimizer.init)(params)
        aligned_opt_candidate = (
            _align_opt_state_empty_slots(_resume_opt_candidate, fresh_opt_state)
            if ssl_grad_clip > 0.0
            else _resume_opt_candidate
        )
        can_restore_opt = (
            aligned_opt_candidate is not None
            and effective_resume_epoch > 0
            and lr_scheduler_override is None
            and _pytrees_compatible(aligned_opt_candidate, fresh_opt_state)
        )
        if can_restore_opt:
            optimizer = unshifted_optimizer
            opt_state = jax.tree.map(
                lambda r, c: jax.device_put(
                    jnp.asarray(c, dtype=np.asarray(r).dtype), cpu_dev
                ),
                fresh_opt_state,
                _normalize_pytree_containers(aligned_opt_candidate),
            )
            restored_opt_state = True
            del fresh_opt_state
        else:
            with jax.default_device(cpu_dev):
                if config.kernel_standardization:
                    ws_sa_init = bool(getattr(config, "ws_self_attention", True))
                    params = jax.jit(
                        partial(standardize_kernels, ws_self_attention=ws_sa_init)
                    )(params)
                if effective_resume_epoch > 0 and lr_scheduler_override is None:
                    _lr_offset = effective_resume_epoch * eff_train_batches
                    shifted_lr = lambda step: base_lr_scheduler(step + _lr_offset)  # noqa: E731
                    optimizer = _build_optimizer(shifted_lr, debug_wd=True)
                else:
                    optimizer = unshifted_optimizer
                opt_state = jax.jit(optimizer.init)(params)
        del _resume_opt_candidate, aligned_opt_candidate

        if effective_resume_epoch > 0:
            ls_info = _resume_train_state.get("loss_scale")
            if (
                loss_scale.is_on
                and isinstance(ls_info, dict)
                and bool(ls_info.get("is_on", False))
            ):
                loss_scale = LossScale(
                    scale=jnp.array(float(ls_info["scale"]), dtype=jnp.float32),
                    counter=jnp.array(int(ls_info["counter"]), dtype=jnp.int32),
                    is_on=True,
                    growth_interval=int(
                        ls_info.get("growth_interval", loss_scale.growth_interval)
                    ),
                )
            if _resume_train_state.get("rng_key") is not None:
                rng_key = jnp.asarray(_resume_train_state["rng_key"], dtype=jnp.uint32)
            else:
                rng_key = jax.random.fold_in(rng_key, int(effective_resume_epoch))

        config._resume_bundle = {
            "effective_resume_epoch": int(effective_resume_epoch),
            "train_state": _resume_train_state,
            "meta": _resume_meta,
            "restored_opt_state": bool(restored_opt_state),
        }
        print(
            f"Resumed from {config.resume_from} "
            f"(epoch offset {effective_resume_epoch}; "
            f"opt_state={'restored' if restored_opt_state else 'fresh'})."
        )
    else:
        with jax.default_device(cpu_dev):
            if config.kernel_standardization:
                ws_sa_init = bool(getattr(config, "ws_self_attention", True))
                params = jax.jit(
                    partial(standardize_kernels, ws_self_attention=ws_sa_init)
                )(params)
            if effective_resume_epoch > 0 and lr_scheduler_override is None:
                _lr_offset = effective_resume_epoch * eff_train_batches
                lr_scheduler = lambda step: base_lr_scheduler(step + _lr_offset)  # noqa: E731
            else:
                lr_scheduler = base_lr_scheduler
            optimizer = _build_optimizer(lr_scheduler, debug_wd=True)
            opt_state = jax.jit(optimizer.init)(params)

    print("Training initialized.")

    return (
        train_ds,
        test_ds,
        model,
        params,
        batch_stats,
        optimizer,
        opt_state,
        loss_scale,
        rng_key,
    )


def replicate_and_shard_training_state(
    params,
    batch_stats,
    opt_state,
    loss_scale,
    rng_key,
):
    return (
        replicate(params),
        replicate(batch_stats),
        replicate(opt_state),
        replicate(loss_scale),
        rng_key,
    )


def unreplicate_training_state(
    params,
    batch_stats,
    opt_state,
    loss_scale,
    rng_key,
):
    return (
        unreplicate(params),
        unreplicate(batch_stats),
        unreplicate(opt_state),
        unreplicate(loss_scale),
        rng_key,
    )


def run_training(
    config,
    train_ds,
    test_ds,
    model,
    params,
    batch_stats,
    optimizer,
    opt_state,
    loss_scale,
    rng_key,
):
    n_dev = jax.local_device_count()
    global_step = 0
    best_test_accuracy = float("-inf")
    best_ema_accuracy = float("-inf")
    label_fraction = float(getattr(config, "label_fraction", 1.0))

    ds_tag = (config.dataset or "dataset").split("/")[-1]
    base_ckpt_name = f"{config.arch}_{ds_tag}_ssl_model_weight.pkl"
    weight_path = os.path.join(config.checkpoint_dir, base_ckpt_name)
    ema_weight_path = weight_path.replace(".pkl", "_ema.pkl")

    resume_bundle = config.__dict__.pop("_resume_bundle", None)
    if resume_bundle is None and getattr(config, "resume_from", ""):
        _rv, _rm = load_checkpoint(config.resume_from)
        _ts = _rv.get("train_state") if isinstance(_rv.get("train_state"), dict) else {}
        resume_bundle = {
            "effective_resume_epoch": _resolve_effective_resume_epoch(config, _ts, _rm),
            "train_state": dict(_ts),
            "meta": _rm,
            "direct_run_training": True,
        }
        del _rv

    effective_resume_epoch = max(0, int(getattr(config, "resume_epoch", 0) or 0))
    resume_ts: dict = {}
    if resume_bundle is not None:
        effective_resume_epoch = int(resume_bundle["effective_resume_epoch"])
        resume_ts = resume_bundle.get("train_state") or {}
        if resume_bundle.get("direct_run_training") and effective_resume_epoch > 0:
            ls_info = resume_ts.get("loss_scale")
            if (
                loss_scale.is_on
                and isinstance(ls_info, dict)
                and bool(ls_info.get("is_on", False))
            ):
                loss_scale = replicate(
                    LossScale(
                        scale=jnp.array(float(ls_info["scale"]), dtype=jnp.float32),
                        counter=jnp.array(int(ls_info["counter"]), dtype=jnp.int32),
                        is_on=True,
                        growth_interval=int(
                            ls_info.get("growth_interval", loss_scale.growth_interval)
                        ),
                    )
                )
            if resume_ts.get("rng_key") is not None:
                rng_key = jnp.asarray(resume_ts["rng_key"], dtype=jnp.uint32)
            else:
                rng_key = jax.random.fold_in(rng_key, int(effective_resume_epoch))

    if effective_resume_epoch > 0:
        if resume_ts.get("global_step") is not None:
            global_step = int(resume_ts["global_step"])
        else:
            global_step = int(effective_resume_epoch) * get_num_batches(
                train_ds, config, "train"
            )
        if os.path.exists(weight_path):
            _wmeta = load_checkpoint_metadata(weight_path) or {}
            _cands = [
                float(v)
                for v in (resume_ts.get("best_test_accuracy"), _wmeta.get("val_centroid_acc"))
                if v is not None and np.isfinite(float(v))
            ]
            if _cands:
                best_test_accuracy = max(_cands)
        if config.ema_decay > 0.0 and os.path.exists(ema_weight_path):
            _emeta = load_checkpoint_metadata(ema_weight_path) or {}
            _ecands = [
                float(v)
                for v in (resume_ts.get("best_ema_accuracy"), _emeta.get("ema_centroid_acc"))
                if v is not None and np.isfinite(float(v))
            ]
            if _ecands:
                best_ema_accuracy = max(_ecands)

    ema_params = jax.tree.map(lambda x: jnp.array(x), params)
    ema_batch_stats = jax.tree.map(lambda x: jnp.array(x), batch_stats)
    if (
        config.ema_decay > 0.0
        and getattr(config, "resume_from", "")
        and effective_resume_epoch > 0
    ):
        abs_resume = os.path.abspath(config.resume_from)
        ema_cand = ema_companion_path(config.resume_from)
        fallback_ema = os.path.join(
            os.path.dirname(abs_resume),
            os.path.basename(ema_weight_path),
        )
        ema_candidates: list[str] = []
        for cand_path in (ema_cand, fallback_ema):
            abs_cand = os.path.abspath(cand_path)
            if (
                abs_cand != abs_resume
                and os.path.exists(cand_path)
                and all(os.path.abspath(p) != abs_cand for p in ema_candidates)
            ):
                ema_candidates.append(cand_path)

        restored_ema = False
        _unrep_p = unreplicate(params)
        _unrep_bs = unreplicate(batch_stats)
        for cand_path in ema_candidates:
            try:
                _ema_vars, _ = load_checkpoint(cand_path, weights_only=True)
            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                KeyError,
                ValueError,
            ) as exc:
                print(
                    f"[WARNING] Failed to load companion EMA checkpoint {cand_path!r} "
                    f"({type(exc).__name__}: {exc}); trying fallback."
                )
                continue
            if _pytrees_compatible(
                _ema_vars.get("params"), _unrep_p
            ) and _pytrees_compatible(_ema_vars.get("batch_stats", {}), _unrep_bs):
                ema_params = replicate(
                    jax.tree.map(
                        lambda r, c: jnp.asarray(c, dtype=np.asarray(r).dtype),
                        _unrep_p,
                        _normalize_pytree_containers(_ema_vars["params"]),
                    )
                )
                ema_batch_stats = replicate(
                    jax.tree.map(
                        lambda r, c: jnp.asarray(c, dtype=np.asarray(r).dtype),
                        _unrep_bs,
                        _normalize_pytree_containers(_ema_vars.get("batch_stats", {})),
                    )
                )
                print(f"Restored EMA weights from {cand_path}.")
                restored_ema = True
                del _ema_vars
                break
            print(
                f"[WARNING] Companion EMA checkpoint {cand_path!r} is incompatible "
                f"with current model parameters; skipping."
            )
            del _ema_vars
        del _unrep_p, _unrep_bs
        if not restored_ema and abs_resume != os.path.abspath(ema_cand):
            print(
                f"[WARNING] No valid companion EMA checkpoint found for {config.resume_from!r}; "
                f"initializing EMA from live weights."
            )

    if config.save_embeddings and effective_resume_epoch == 0:
        emb_dir = os.path.join(config.output_dir, "embeddings")
        shutil.rmtree(emb_dir, ignore_errors=True)
        os.makedirs(emb_dir, exist_ok=True)

    loss_ref = None
    if config.spike_guard_factor > 0.0:
        if (
            effective_resume_epoch > 0
            and resume_ts.get("loss_ref") is not None
            and float(resume_ts["loss_ref"]) >= 0.0
        ):
            loss_ref = replicate(jnp.array(float(resume_ts["loss_ref"]), jnp.float32))
        else:
            loss_ref = replicate(jnp.array(-1.0, jnp.float32))
    consecutive_skips = 0

    loss_opts = loss_options_from_config(config)
    cls_active = (
        bool(getattr(config, "use_cls_token", True))
        and float(getattr(config, "cls_loss_weight", 0.0)) > 0.0
    )
    cls_needs_areas = cls_active and bool(getattr(config, "cls_area_weight_pos", True))
    need_crop_areas = (
        bool(getattr(config, "crop_area_weighting", True)) or cls_needs_areas
    )
    need_crop_boxes = (
        bool(config.multi_crop)
        and float(getattr(config, "roi_align_weight", 0.0) or 0.0) > 0.0
    )

    use_dp_ramp = (
        float(getattr(config, "vit_drop_path", 0.0) or 0.0) > 0.0
        and bool(getattr(config, "vit_drop_path_warmup_ramp", True))
    )
    use_roi_ramp = need_crop_boxes

    raw_train_batches = max(1, get_num_batches(train_ds, config, "train"))
    max_s_run = int(getattr(config, "max_steps_per_epoch", 0) or 0)
    num_train_batches_total = (
        min(raw_train_batches, max_s_run) if max_s_run > 0 else raw_train_batches
    )
    warmup_steps_total = int(config.warmup_epochs) * num_train_batches_total
    total_steps_run = max(1, int(config.epochs) * num_train_batches_total)
    post_warmup_steps_total = max(total_steps_run - warmup_steps_total, 1)
    _raw_dpr_cfg = getattr(config, "vit_drop_path_ramp_epochs", 20)
    dp_ramp_epochs_cfg = 20 if _raw_dpr_cfg is None else int(_raw_dpr_cfg)
    if dp_ramp_epochs_cfg < 0:
        raise ValueError(
            f"vit_drop_path_ramp_epochs must be >= 0, got {dp_ramp_epochs_cfg}."
        )
    dp_ramp_steps = (
        max(1, min(dp_ramp_epochs_cfg * num_train_batches_total, post_warmup_steps_total))
        if dp_ramp_epochs_cfg > 0
        else post_warmup_steps_total
    )
    base_dp_rate = float(getattr(config, "vit_drop_path", 0.0) or 0.0)
    min_lr_ratio_run = float(getattr(config, "min_lr_ratio", 0.01))
    end_lr_run = min(float(config.lr), max(0.0, min_lr_ratio_run * float(config.lr)))
    init_lr_run = min(1e-6, float(config.lr))
    decay_steps_run = max(total_steps_run, warmup_steps_total + 1)
    ema_end_cfg = float(getattr(config, "ema_decay_end", 0.0) or 0.0)
    log_traces_enabled = bool(getattr(config, "trackio_log_traces", True))
    pca_every_epochs = max(0, int(getattr(config, "trackio_pca_every_epochs", 0) or 0))

    if log_traces_enabled and effective_resume_epoch > 0:
        backfill_epoch_traces_from_metrics(up_to_step=effective_resume_epoch)
        now_res_iso = datetime.now(timezone.utc).isoformat()
        res_tr = make_trace(
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Resume training from {config.resume_from!r} at epoch "
                        f"{effective_resume_epoch}/{config.epochs} (global_step={global_step})"
                    ),
                },
                {
                    "role": "assistant",
                    "content": (
                        f"Restored epoch={effective_resume_epoch}, global_step={global_step}, "
                        f"best_val_cent="
                        f"{f'{best_test_accuracy:.4f}' if math.isfinite(best_test_accuracy) else 'n/a'}, "
                        f"best_ema_cent="
                        f"{f'{best_ema_accuracy:.4f}' if math.isfinite(best_ema_accuracy) else 'n/a'}, "
                        f"vit_drop_path={base_dp_rate:.4f} (ramp_epochs={dp_ramp_epochs_cfg}, "
                        f"ramp_steps={dp_ramp_steps})."
                    ),
                },
            ],
            metadata={
                "status": "ok",
                "event": "resume",
                "epoch": int(effective_resume_epoch),
                "global_step": int(global_step),
                "resume_from": str(config.resume_from),
                "vit_drop_path": float(base_dp_rate),
                "vit_drop_path_ramp_epochs": int(dp_ramp_epochs_cfg),
            },
            spans=[
                {
                    "id": f"resume_ep{effective_resume_epoch:03d}",
                    "name": "resume_checkpoint",
                    "kind": "span",
                    "status": "ok",
                    "start_time": now_res_iso,
                    "end_time": now_res_iso,
                    "duration_ms": 0.0,
                    "input": {
                        "resume_from": str(config.resume_from),
                        "vit_drop_path": float(base_dp_rate),
                        "vit_drop_path_ramp_epochs": int(dp_ramp_epochs_cfg),
                    },
                    "output": {
                        "effective_resume_epoch": int(effective_resume_epoch),
                        "global_step": int(global_step),
                        "best_test_accuracy": (
                            float(best_test_accuracy)
                            if math.isfinite(best_test_accuracy)
                            else None
                        ),
                        "best_ema_accuracy": (
                            float(best_ema_accuracy)
                            if math.isfinite(best_ema_accuracy)
                            else None
                        ),
                    },
                }
            ],
        )
        if res_tr is not None:
            log_trace_only("resume_trace", res_tr, step=int(effective_resume_epoch))

    if effective_resume_epoch >= int(config.epochs):
        print(
            f"Checkpoint already at epoch {effective_resume_epoch}/{config.epochs}; "
            f"nothing left to train (pass --resume_epoch -1 to warm-start from epoch 0)."
        )

    if config.alloc_warmup_step and effective_resume_epoch < int(config.epochs):
        state_tuple = (
            params,
            batch_stats,
            ema_params,
            ema_batch_stats,
            opt_state,
            loss_scale,
        )
        shardings = jax.tree.map(
            lambda x: getattr(x, "sharding", None), state_tuple
        )
        snapshot = jax.device_get(state_tuple)
        del state_tuple
        per_dev_bs = config.batch_size // n_dev
        n_views = effective_image_variants(config)
        _warmup_dtype = (
            jnp.bfloat16 if config.compute_dtype == "bfloat16" else jnp.float32
        )
        if config.multi_crop:
            warmup_images = (
                jnp.zeros(
                    (
                        n_dev,
                        per_dev_bs,
                        config.n_global_crops,
                        config.img_size,
                        config.img_size,
                        3,
                    ),
                    _warmup_dtype,
                ),
                jnp.zeros(
                    (
                        n_dev,
                        per_dev_bs,
                        config.n_local_crops,
                        config.local_crop_size,
                        config.local_crop_size,
                        3,
                    ),
                    _warmup_dtype,
                ),
            )
        else:
            warmup_images = jnp.zeros(
                (n_dev, per_dev_bs, n_views, config.img_size, config.img_size, 3),
                _warmup_dtype,
            )
        warmup_labels = jnp.zeros((n_dev, per_dev_bs, n_views), jnp.int32)
        warmup_areas = (
            jnp.ones((n_dev, per_dev_bs, n_views), jnp.float32)
            if need_crop_areas
            else None
        )
        warmup_boxes = (
            jnp.broadcast_to(
                jnp.array([0.0, 0.0, 1.0, 1.0, 0.0], dtype=jnp.float32),
                (n_dev, per_dev_bs, n_views, 5),
            )
            if need_crop_boxes
            else None
        )
        warmup_dp_scale = (
            np.zeros(n_dev, dtype=np.float32) if use_dp_ramp else None
        )
        warmup_roi_scale = (
            np.zeros(n_dev, dtype=np.float32) if use_roi_ramp else None
        )
        warmup_out = update_step(
            model.apply,
            params,
            batch_stats,
            ema_params,
            ema_batch_stats,
            optimizer,
            opt_state,
            loss_scale,
            warmup_images,
            warmup_labels,
            jax.random.split(jax.random.PRNGKey(0), n_dev),
            np.zeros(n_dev, dtype=np.float32),
            config.kernel_standardization,
            loss_opts,
            loss_ref,
            config.pin_encoder_norm_affine,
            warmup_areas,
            warmup_boxes,
            warmup_dp_scale,
            warmup_roi_scale,
        )
        warmup_out[6].block_until_ready()
        del (
            warmup_out,
            warmup_images,
            warmup_labels,
            warmup_areas,
            warmup_boxes,
            warmup_dp_scale,
            warmup_roi_scale,
        )
        (
            params,
            batch_stats,
            ema_params,
            ema_batch_stats,
            opt_state,
            loss_scale,
        ) = jax.tree.map(
            lambda arr, sh: jax.device_put(arr, sh) if sh is not None else jax.device_put(arr),
            snapshot,
            shardings,
        )
        del snapshot, shardings

    def _masked_data_iterator(ds):
        pre_masked = bool(getattr(ds, "_labels_pre_masked", False))
        for batch in data_iterator(ds):
            if label_fraction < 1.0 and not pre_masked:
                imgs_np = np.asarray(batch["images"])
                lbls_np = np.asarray(batch["label"])
                flat_imgs = imgs_np.reshape(-1, *imgs_np.shape[2:])
                flat_lbls = lbls_np.reshape(-1)
                masked = _mask_labels_deterministic(
                    flat_imgs, flat_lbls, label_fraction, int(config.seed)
                )
                new_batch = {
                    "images": batch["images"],
                    "label": masked.reshape(lbls_np.shape),
                }
                if "valid_hw" in batch:
                    new_batch["valid_hw"] = batch["valid_hw"]
                batch = new_batch
            yield batch

    for epoch in range(effective_resume_epoch + 1, config.epochs + 1):
        t0 = time.time()
        t0_iso = datetime.now(timezone.utc).isoformat()
        epoch_start_step = global_step
        total_loss = 0.0
        total_centroid_accuracy = 0.0
        total_metrics = {}
        num_batches = 0
        epoch_skips = 0
        with tqdm(
            total=num_train_batches_total,
            leave=False,
            desc=f"Epoch {epoch}/{config.epochs}",
            bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}",
        ) as pbar:
            train_iter = prefetch_to_device(_masked_data_iterator(train_ds), size=2)
            try:
                for batch in train_iter:
                    global_step += 1

                    images = batch["images"]
                    labels = batch["label"]
                    valid_hw = batch.get("valid_hw")

                    rng_key, aug_key, dropout_key = jax.random.split(rng_key, 3)
                    aug_keys = jax.random.split(aug_key, n_dev)
                    dropout_keys = jax.random.split(dropout_key, n_dev)

                    out_dtype = (
                        jnp.bfloat16 if config.compute_dtype == "bfloat16" else None
                    )
                    crop_areas = None
                    crop_boxes = None
                    if config.multi_crop:
                        aug_res = pmap_augment_and_prepare_mcrop(
                            images,
                            labels,
                            aug_keys,
                            config.augs,
                            config.n_global_crops,
                            config.n_local_crops,
                            config.img_size,
                            config.local_crop_size,
                            config.aug_chunk_size,
                            out_dtype,
                            valid_hw,
                            need_crop_areas,
                            need_crop_boxes,
                        )
                        if need_crop_areas and need_crop_boxes:
                            images, labels, crop_areas, crop_boxes = aug_res
                            crop_areas.block_until_ready()
                            crop_boxes.block_until_ready()
                        elif need_crop_areas:
                            images, labels, crop_areas = aug_res
                            crop_areas.block_until_ready()
                        elif need_crop_boxes:
                            images, labels, crop_boxes = aug_res
                            crop_boxes.block_until_ready()
                        else:
                            images, labels = aug_res
                        jax.tree.map(lambda x: x.block_until_ready(), images)
                    else:
                        aug_res = pmap_augment_and_prepare(
                            images,
                            labels,
                            aug_keys,
                            config.augs,
                            effective_image_variants(config),
                            config.img_size,
                            config.aug_chunk_size,
                            out_dtype,
                            valid_hw,
                            need_crop_areas,
                        )
                        if need_crop_areas:
                            images, labels, crop_areas = aug_res
                            crop_areas.block_until_ready()
                        else:
                            images, labels = aug_res
                        images.block_until_ready()
                    labels.block_until_ready()

                    if config.ema_decay > 0.0:
                        if ema_end_cfg > 0.0:
                            prog = min(
                                1.0,
                                max(
                                    0.0,
                                    float(global_step - 1)
                                    / float(max(total_steps_run - 1, 1)),
                                ),
                            )
                            sched_ema = ema_end_cfg - (
                                ema_end_cfg - float(config.ema_decay)
                            ) * 0.5 * (1.0 + math.cos(math.pi * prog))
                        else:
                            sched_ema = float(config.ema_decay)
                        ema_decay_t = np.full(
                            n_dev,
                            min(
                                sched_ema,
                                (1.0 + global_step) / (10.0 + global_step),
                            ),
                            dtype=np.float32,
                        )
                    else:
                        ema_decay_t = np.zeros(n_dev, dtype=np.float32)

                    if use_dp_ramp:
                        if global_step <= warmup_steps_total:
                            dp_val = 0.0
                        else:
                            dp_val = min(
                                1.0,
                                max(
                                    0.0,
                                    float(global_step - warmup_steps_total)
                                    / float(dp_ramp_steps),
                                ),
                            )
                        dp_scale_t = np.full(n_dev, dp_val, dtype=np.float32)
                    else:
                        dp_val = 1.0 if base_dp_rate > 0.0 else 0.0
                        dp_scale_t = None

                    if use_roi_ramp:
                        if global_step <= warmup_steps_total:
                            roi_val = 0.0
                        else:
                            roi_ramp_len = (
                                max(1, min(warmup_steps_total, post_warmup_steps_total))
                                if warmup_steps_total > 0
                                else 1
                            )
                            roi_val = min(
                                1.0,
                                max(
                                    0.0,
                                    float(global_step - warmup_steps_total)
                                    / float(roi_ramp_len),
                                ),
                            )
                        roi_scale_t = np.full(n_dev, roi_val, dtype=np.float32)
                    else:
                        roi_val = 1.0 if need_crop_boxes else 0.0
                        roi_scale_t = None

                    lr_step = _eval_warmup_cosine_lr(
                        max(global_step - 1, 0),
                        init_lr_run,
                        float(config.lr),
                        warmup_steps_total,
                        decay_steps_run,
                        end_lr_run,
                    )
                    dp_eff_step = base_dp_rate * dp_val
                    roi_scale_step = (
                        roi_val if (use_roi_ramp or need_crop_boxes) else 0.0
                    )
                    ema_eff_step = float(ema_decay_t[0])

                    (
                        params,
                        batch_stats,
                        ema_params,
                        ema_batch_stats,
                        opt_state,
                        loss_scale,
                        loss_val,
                        centroid_accuracy,
                        step_metrics,
                        new_loss_ref,
                    ) = update_step(
                        model.apply,
                        params,
                        batch_stats,
                        ema_params,
                        ema_batch_stats,
                        optimizer,
                        opt_state,
                        loss_scale,
                        images,
                        labels,
                        dropout_keys,
                        ema_decay_t,
                        config.kernel_standardization,
                        loss_opts,
                        loss_ref,
                        config.pin_encoder_norm_affine,
                        crop_areas,
                        crop_boxes,
                        dp_scale_t,
                        roi_scale_t,
                    )
                    loss_ref = new_loss_ref

                    loss_host, cent_acc_host, host_metrics = jax.device_get(
                        (loss_val, centroid_accuracy, step_metrics)
                    )

                    if float(host_metrics["spike_skip"][0]) > 0.5:
                        consecutive_skips += 1
                        epoch_skips += 1
                    else:
                        consecutive_skips = 0

                    total_loss += float(loss_host[0])
                    total_centroid_accuracy += float(np.mean(cent_acc_host))

                    for k, v in host_metrics.items():
                        total_metrics[k] = total_metrics.get(k, 0.0) + float(v[0])
                    total_metrics["lr"] = total_metrics.get("lr", 0.0) + lr_step
                    total_metrics["ema_decay_eff"] = (
                        total_metrics.get("ema_decay_eff", 0.0) + ema_eff_step
                    )
                    total_metrics["drop_path_scale"] = (
                        total_metrics.get("drop_path_scale", 0.0) + dp_val
                    )
                    total_metrics["drop_path_eff"] = (
                        total_metrics.get("drop_path_eff", 0.0) + dp_eff_step
                    )
                    total_metrics["roi_scale"] = (
                        total_metrics.get("roi_scale", 0.0) + roi_scale_step
                    )

                    num_batches += 1
                    pbar.update(1)

                    def _inst(key):
                        v = host_metrics.get(key)
                        return float(v[0]) if v is not None else float("nan")

                    postfix = (
                        f"Loss: {total_loss / num_batches:.4f}  "
                        f"Centroid-Acc: {total_centroid_accuracy / num_batches:.4f}  "
                        f"ls {_inst('loss_supervised'):.2f} "
                        f"ld {_inst('loss_distill'):.3f} "
                        f"vT {_inst('view_temperature'):.3f} "
                        f"g {_inst('grad_norm'):.2f} "
                        f"gs {_inst('ssl_grad_norm'):.3f} "
                        f"istd {_inst('input_std'):.3f}"
                    )
                    if base_dp_rate > 0.0:
                        postfix += f" dp {dp_eff_step:.4f}"
                    if config.spike_guard_factor > 0.0:
                        postfix += f" sk {epoch_skips}/{consecutive_skips}"
                    pbar.set_postfix_str(postfix)

                    if spike_breaker_tripped(
                        consecutive_skips, config.spike_guard_max_consecutive_skips
                    ):
                        msg = (
                            f"SPIKE GUARD CIRCUIT BREAKER: {consecutive_skips} "
                            f"consecutive skipped steps (loss > "
                            f"{config.spike_guard_factor}x ref) at epoch {epoch}, "
                            f"global step {global_step}."
                        )
                        print(f"\n{'=' * 70}\n{msg}\n{'=' * 70}", flush=True)
                        raise SpikeGuardTrip(msg)

                    if (
                        getattr(config, "max_steps_per_epoch", 0) > 0
                        and num_batches >= int(config.max_steps_per_epoch)
                    ):
                        break
            finally:
                if hasattr(train_iter, "close"):
                    train_iter.close()
                del train_iter

        t_train_end = time.time()
        t_train_end_iso = datetime.now(timezone.utc).isoformat()
        train_phase_s = max(0.0, t_train_end - t0)
        avg_loss = total_loss / num_batches
        avg_centroid_accuracy = float(total_centroid_accuracy / num_batches)
        avg_train_metrics = {k: v / num_batches for k, v in total_metrics.items()}

        do_pca_snap = pca_every_epochs > 0 and (
            epoch % pca_every_epochs == 0
            or epoch == int(config.epochs)
            or epoch == effective_resume_epoch + 1
        )
        t_eval_live_0 = time.time()
        t_eval_live_0_iso = datetime.now(timezone.utc).isoformat()
        (
            test_accuracy,
            test_centroid_acc,
            mean_norm,
            _test_embeddings,
            _test_embeddings_linear,
            test_logits,
            test_labels,
            live_extra_eval,
        ) = eval_test_sets(
            config,
            test_ds,
            model,
            params,
            batch_stats,
            "Evaluating",
            return_extra_metrics=True,
            keep_cls_cert_embs=(do_pca_snap and config.ema_decay <= 0.0),
        )
        t_eval_live_end = time.time()
        t_eval_live_end_iso = datetime.now(timezone.utc).isoformat()
        eval_live_s = max(0.0, t_eval_live_end - t_eval_live_0)

        ema_accuracy = None
        ema_centroid_acc = None
        ema_mean_norm = None
        ema_embs_for_pca = None
        ema_extra_eval: dict[str, object] = {}
        eval_ema_s = 0.0
        t_eval_ema_0_iso = None
        t_eval_ema_end_iso = None
        if config.ema_decay > 0.0:
            t_eval_ema_0 = time.time()
            t_eval_ema_0_iso = datetime.now(timezone.utc).isoformat()
            (
                ema_accuracy,
                ema_centroid_acc,
                ema_mean_norm,
                _ema_embs,
                _,
                _,
                _,
                ema_extra_eval,
            ) = eval_test_sets(
                config,
                test_ds,
                model,
                ema_params,
                ema_batch_stats,
                "Evaluating EMA",
                return_extra_metrics=True,
                keep_cls_cert_embs=do_pca_snap,
            )
            t_eval_ema_end_iso = datetime.now(timezone.utc).isoformat()
            eval_ema_s = max(0.0, time.time() - t_eval_ema_0)
            if do_pca_snap:
                ema_embs_for_pca = ema_extra_eval.pop("_cls_cert_embs", None)
                if ema_embs_for_pca is None:
                    ema_embs_for_pca = np.asarray(_ema_embs)
            else:
                ema_extra_eval.pop("_cls_cert_embs", None)
            del _ema_embs

        live_pca_cls_cert = live_extra_eval.pop("_cls_cert_embs", None)

        pca_media_obj = None
        if do_pca_snap:
            pca_src = (
                ema_embs_for_pca
                if ema_embs_for_pca is not None
                else (
                    live_pca_cls_cert
                    if live_pca_cls_cert is not None
                    else np.asarray(_test_embeddings)
                )
            )
            pca_tag = (
                "EMA [CLS+Cert]"
                if (ema_embs_for_pca is not None and "cls_cert_1nn_acc" in ema_extra_eval)
                else (
                    "EMA"
                    if ema_embs_for_pca is not None
                    else ("[CLS+Cert]" if live_pca_cls_cert is not None else "Live")
                )
            )
            pca_png_path = os.path.join(
                config.output_dir, "pca_snapshot_latest.png"
            )
            rendered = plot_pca_subset_snapshot(
                pca_src,
                test_labels,
                pca_png_path,
                seed=int(config.seed),
                title=f"Epoch {epoch:03d} Val 3D PCA ({pca_tag})",
                class_names=getattr(config, "labels", None),
            )
            if rendered is not None:
                pca_media_obj = make_image(
                    rendered,
                    caption=f"Epoch {epoch:03d} {pca_tag} Validation 3D PCA Snapshot",
                )
            del pca_src
        ema_embs_for_pca = None
        live_pca_cls_cert = None

        if config.save_embeddings:
            emb_dir = os.path.join(config.output_dir, "embeddings")
            os.makedirs(emb_dir, exist_ok=True)
            emb_path = os.path.join(emb_dir, f"epoch_{epoch:03d}.npz")
            np.savez(
                emb_path,
                embeddings=np.asarray(test_logits),
                labels=np.asarray(test_labels),
            )
        _test_embeddings = None
        _test_embeddings_linear = None
        test_logits = None
        test_labels = None

        epoch_time = time.time() - t0
        t_epoch_end_iso = datetime.now(timezone.utc).isoformat()
        log_str = (
            f"Epoch {epoch:03d}/{config.epochs:03d} | "
            f"Time: {epoch_time:.1f}s | "
            f"Loss: {avg_loss:.4f} | "
            f"Train Centroid Acc: {avg_centroid_accuracy:.4f} | "
            f"Val 1-NN: {test_accuracy:.4f} | "
            f"Val Centroid Acc: {test_centroid_acc:.4f}"
        )
        if "cls_cert_1nn_acc" in live_extra_eval:
            log_str += (
                f" | [CLS+Cert] 1-NN: {float(live_extra_eval['cls_cert_1nn_acc']):.4f} "
                f"Ridge: {float(live_extra_eval['cls_cert_loo_ridge_acc']):.4f}"
            )
        if ema_centroid_acc is not None:
            log_str += (
                f" | EMA 1-NN: {ema_accuracy:.4f} | "
                f"EMA Centroid Acc: {ema_centroid_acc:.4f}"
            )
            if "cls_cert_1nn_acc" in ema_extra_eval:
                log_str += (
                    f" | EMA [CLS+Cert] 1-NN: {float(ema_extra_eval['cls_cert_1nn_acc']):.4f} "
                    f"Ridge: {float(ema_extra_eval['cls_cert_loo_ridge_acc']):.4f}"
                )
        print(log_str, end="")

        log_payload: dict[str, object] = {
            "train loss": avg_loss,
            "train_centroid_acc": avg_centroid_accuracy,
            "1NN test acc": float(test_accuracy),
            "centroid test acc": float(test_centroid_acc),
            "test norm": float(mean_norm),
            "loss scale": float(loss_scale.scale[0]),
            **{f"Train/{k}": v for k, v in avg_train_metrics.items()},
            **{f"Val/{k}": float(v) for k, v in live_extra_eval.items()},
        }
        if "cls_cert_1nn_acc" in live_extra_eval:
            log_payload["1NN test acc [CLS+Cert]"] = float(
                live_extra_eval["cls_cert_1nn_acc"]
            )
            log_payload["20NN test acc [CLS+Cert]"] = float(
                live_extra_eval["cls_cert_20nn_acc"]
            )
            log_payload["LOO-NCM test acc [CLS+Cert]"] = float(
                live_extra_eval["cls_cert_zscore_loo_ncm_acc"]
            )
            log_payload["LOO-Ridge test acc [CLS+Cert]"] = float(
                live_extra_eval["cls_cert_loo_ridge_acc"]
            )
        is_b1_cert_base = str(getattr(config, "pooling", "certainty")) == "certainty"
        if ema_centroid_acc is not None:
            log_payload["EMA 1NN test acc"] = float(ema_accuracy)
            log_payload["EMA centroid test acc"] = float(ema_centroid_acc)
            if ema_mean_norm is not None:
                log_payload["Val/ema_test_norm"] = float(ema_mean_norm)
                if is_b1_cert_base:
                    log_payload["Val/ema_b1_cert_norm"] = float(ema_mean_norm)
            for k, v in ema_extra_eval.items():
                log_payload[f"Val/ema_{k}"] = float(v)
            if "cls_cert_1nn_acc" in ema_extra_eval:
                log_payload["EMA 1NN test acc [CLS+Cert]"] = float(
                    ema_extra_eval["cls_cert_1nn_acc"]
                )
                log_payload["EMA 20NN test acc [CLS+Cert]"] = float(
                    ema_extra_eval["cls_cert_20nn_acc"]
                )
                log_payload["EMA LOO-NCM test acc [CLS+Cert]"] = float(
                    ema_extra_eval["cls_cert_zscore_loo_ncm_acc"]
                )
                log_payload["EMA LOO-Ridge test acc [CLS+Cert]"] = float(
                    ema_extra_eval["cls_cert_loo_ridge_acc"]
                )
        if pca_media_obj is not None:
            log_payload["Media/val_pca_snapshot"] = pca_media_obj

        if log_traces_enabled:
            spans_ep = [
                {
                    "id": f"ep{epoch:03d}",
                    "name": f"epoch_{epoch:03d}",
                    "kind": "span",
                    "status": "ok" if epoch_skips == 0 else "warn",
                    "start_time": t0_iso,
                    "end_time": t_epoch_end_iso,
                    "duration_ms": round(epoch_time * 1000.0, 2),
                },
                {
                    "id": f"ep{epoch:03d}_train",
                    "parent_id": f"ep{epoch:03d}",
                    "name": "ssl_train_steps",
                    "kind": "span",
                    "status": "ok" if epoch_skips == 0 else "warn",
                    "start_time": t0_iso,
                    "end_time": t_train_end_iso,
                    "duration_ms": round(train_phase_s * 1000.0, 2),
                    "input": {
                        "batches": int(num_batches),
                        "step_start": int(epoch_start_step + 1),
                        "step_end": int(global_step),
                        "lr": round(float(avg_train_metrics.get("lr", 0.0)), 8),
                        "drop_path_eff": round(
                            float(avg_train_metrics.get("drop_path_eff", 0.0)), 6
                        ),
                        "roi_scale": round(
                            float(avg_train_metrics.get("roi_scale", 0.0)), 6
                        ),
                        "ema_decay_eff": round(
                            float(avg_train_metrics.get("ema_decay_eff", 0.0)), 6
                        ),
                    },
                    "output": {
                        "loss": round(float(avg_loss), 6),
                        "loss_supervised": round(
                            float(avg_train_metrics.get("loss_supervised", 0.0)), 6
                        ),
                        "loss_distill": round(
                            float(avg_train_metrics.get("loss_distill", 0.0)), 6
                        ),
                        "ssl_grad_norm": round(
                            float(avg_train_metrics.get("ssl_grad_norm", 0.0)), 6
                        ),
                        "probe_grad_norm": round(
                            float(avg_train_metrics.get("probe_grad_norm", 0.0)), 6
                        ),
                        "spike_skips": int(epoch_skips),
                    },
                },
                {
                    "id": f"ep{epoch:03d}_eval_live",
                    "parent_id": f"ep{epoch:03d}",
                    "name": "online_eval_live",
                    "kind": "tool",
                    "status": "ok",
                    "start_time": t_eval_live_0_iso,
                    "end_time": t_eval_live_end_iso,
                    "duration_ms": round(eval_live_s * 1000.0, 2),
                    "output": {
                        ("b1_cert_1nn" if is_b1_cert_base else "val_1nn"): round(
                            float(test_accuracy), 5
                        ),
                        ("b1_cert_centroid" if is_b1_cert_base else "val_centroid"): round(
                            float(test_centroid_acc), 5
                        ),
                        **{
                            k: round(float(v), 5)
                            for k, v in live_extra_eval.items()
                        },
                    },
                },
            ]
            if ema_centroid_acc is not None:
                spans_ep.append(
                    {
                        "id": f"ep{epoch:03d}_eval_ema",
                        "parent_id": f"ep{epoch:03d}",
                        "name": "online_eval_ema",
                        "kind": "tool",
                        "status": "ok",
                        "start_time": t_eval_ema_0_iso or t_eval_live_end_iso,
                        "end_time": t_eval_ema_end_iso or t_epoch_end_iso,
                        "duration_ms": round(eval_ema_s * 1000.0, 2),
                        "output": {
                            (
                                "ema_b1_cert_1nn" if is_b1_cert_base else "ema_val_1nn"
                            ): round(float(ema_accuracy), 5),
                            (
                                "ema_b1_cert_centroid"
                                if is_b1_cert_base
                                else "ema_val_centroid"
                            ): round(float(ema_centroid_acc), 5),
                            **{
                                f"ema_{k}": round(float(v), 5)
                                for k, v in ema_extra_eval.items()
                            },
                        },
                    }
                )
            ep_trace = make_trace(
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Epoch {epoch:03d}/{config.epochs:03d} "
                            f"(steps {epoch_start_step + 1}..{global_step}, "
                            f"lr={avg_train_metrics.get('lr', 0.0):.6g}, "
                            f"dp_eff={avg_train_metrics.get('drop_path_eff', 0.0):.4f}, "
                            f"roi_scale={avg_train_metrics.get('roi_scale', 0.0):.4f})"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": log_str,
                    },
                ],
                metadata={
                    "status": "ok" if epoch_skips == 0 else "warn",
                    "duration_ms": round(epoch_time * 1000.0, 2),
                    "epoch": int(epoch),
                    "epochs": int(config.epochs),
                    "global_step": int(global_step),
                    "num_batches": int(num_batches),
                    "spike_skips": int(epoch_skips),
                },
                spans=spans_ep,
            )
            if ep_trace is not None:
                log_payload["epoch_trace"] = ep_trace

        log_metrics(log_payload, step=epoch)

        is_new_best_live = float(test_centroid_acc) > best_test_accuracy or not os.path.exists(
            weight_path
        )
        if is_new_best_live:
            best_test_accuracy = max(best_test_accuracy, float(test_centroid_acc))

        is_new_best_ema = ema_centroid_acc is not None and (
            float(ema_centroid_acc) > best_ema_accuracy
            or not os.path.exists(ema_weight_path)
        )
        if is_new_best_ema:
            best_ema_accuracy = max(best_ema_accuracy, float(ema_centroid_acc))

        ckpt_every = int(getattr(config, "checkpoint_every_epochs", 0) or 0)
        raw_milestones = str(getattr(config, "checkpoint_milestones", "") or "")
        milestone_epochs = {
            int(tok.strip())
            for tok in raw_milestones.split(",")
            if tok.strip().isdigit()
        }
        is_milestone = (ckpt_every > 0 and epoch % ckpt_every == 0) or (
            epoch in milestone_epochs
        )
        is_final_epoch = (
            bool(getattr(config, "save_final_checkpoint", True))
            and epoch == int(config.epochs)
        )
        save_latest = bool(getattr(config, "save_latest_checkpoint", True))

        host_params = None
        host_batch_stats = None
        host_opt_state = None
        ckpt_train_state = None
        if is_new_best_live or save_latest or is_milestone or is_final_epoch:
            (
                unrep_params,
                unrep_batch_stats,
                unrep_opt_state,
                unrep_loss_scale,
                _,
            ) = unreplicate_training_state(
                params,
                batch_stats,
                opt_state,
                loss_scale,
                rng_key,
            )
            host_params, host_batch_stats, host_opt_state = jax.device_get(
                (unrep_params, unrep_batch_stats, unrep_opt_state)
            )
            ckpt_train_state = {
                "epoch": int(epoch),
                "global_step": int(global_step),
                "best_test_accuracy": float(best_test_accuracy),
                "best_ema_accuracy": float(best_ema_accuracy),
                "loss_ref": (
                    float(unreplicate(loss_ref)) if loss_ref is not None else None
                ),
                "loss_scale": {
                    "scale": float(unrep_loss_scale.scale),
                    "counter": int(unrep_loss_scale.counter),
                    "is_on": bool(unrep_loss_scale.is_on),
                    "growth_interval": int(unrep_loss_scale.growth_interval),
                },
                "rng_key": np.asarray(jax.device_get(rng_key)),
            }
            del unrep_params, unrep_batch_stats, unrep_opt_state, unrep_loss_scale

        host_ema_params = None
        host_ema_batch_stats = None
        if ema_centroid_acc is not None and (
            is_new_best_ema or save_latest or is_milestone or is_final_epoch
        ):
            host_ema_params, host_ema_batch_stats = jax.device_get(
                (unreplicate(ema_params), unreplicate(ema_batch_stats))
            )

        if is_new_best_live:
            save_checkpoint(
                weight_path,
                host_params,
                host_batch_stats,
                config=config,
                extra_meta={
                    "epoch": int(epoch),
                    "is_ema": False,
                    "val_centroid_acc": float(test_centroid_acc),
                    "val_1nn_acc": float(test_accuracy),
                },
                opt_state=host_opt_state,
                train_state=ckpt_train_state,
            )
            print("  <--", end="")

        if is_new_best_ema:
            save_checkpoint(
                ema_weight_path,
                host_ema_params,
                host_ema_batch_stats,
                config=config,
                extra_meta={
                    "epoch": int(epoch),
                    "is_ema": True,
                    "ema_centroid_acc": float(ema_centroid_acc),
                    "ema_1nn_acc": float(ema_accuracy),
                },
            )
            print("  <--EMA", end="")

        if save_latest:
            save_checkpoint(
                weight_path.replace(".pkl", "_latest.pkl"),
                host_params,
                host_batch_stats,
                config=config,
                extra_meta={
                    "epoch": int(epoch),
                    "is_ema": False,
                    "is_latest": True,
                    "val_centroid_acc": float(test_centroid_acc),
                    "val_1nn_acc": float(test_accuracy),
                },
                opt_state=host_opt_state,
                train_state=ckpt_train_state,
            )
            if ema_centroid_acc is not None:
                save_checkpoint(
                    ema_weight_path.replace("_ema.pkl", "_ema_latest.pkl"),
                    host_ema_params,
                    host_ema_batch_stats,
                    config=config,
                    extra_meta={
                        "epoch": int(epoch),
                        "is_ema": True,
                        "is_latest": True,
                        "ema_centroid_acc": float(ema_centroid_acc),
                        "ema_1nn_acc": float(ema_accuracy),
                    },
                )

        if is_milestone:
            ep_tag = f"_ep{int(epoch):03d}.pkl"
            save_checkpoint(
                weight_path.replace(".pkl", ep_tag),
                host_params,
                host_batch_stats,
                config=config,
                extra_meta={
                    "epoch": int(epoch),
                    "is_ema": False,
                    "is_milestone": True,
                    "val_centroid_acc": float(test_centroid_acc),
                    "val_1nn_acc": float(test_accuracy),
                },
                opt_state=host_opt_state,
                train_state=ckpt_train_state,
            )
            if ema_centroid_acc is not None:
                save_checkpoint(
                    ema_weight_path.replace("_ema.pkl", f"_ema{ep_tag}"),
                    host_ema_params,
                    host_ema_batch_stats,
                    config=config,
                    extra_meta={
                        "epoch": int(epoch),
                        "is_ema": True,
                        "is_milestone": True,
                        "ema_centroid_acc": float(ema_centroid_acc),
                        "ema_1nn_acc": float(ema_accuracy),
                    },
                )
            print(f"  [saved ep{int(epoch):03d}]", end="")

        if is_final_epoch:
            save_checkpoint(
                weight_path.replace(".pkl", "_final.pkl"),
                host_params,
                host_batch_stats,
                config=config,
                extra_meta={
                    "epoch": int(epoch),
                    "is_ema": False,
                    "is_final": True,
                    "val_centroid_acc": float(test_centroid_acc),
                    "val_1nn_acc": float(test_accuracy),
                },
                opt_state=host_opt_state,
                train_state=ckpt_train_state,
            )
            if ema_centroid_acc is not None:
                save_checkpoint(
                    ema_weight_path.replace("_ema.pkl", "_ema_final.pkl"),
                    host_ema_params,
                    host_ema_batch_stats,
                    config=config,
                    extra_meta={
                        "epoch": int(epoch),
                        "is_ema": True,
                        "is_final": True,
                        "ema_centroid_acc": float(ema_centroid_acc),
                        "ema_1nn_acc": float(ema_accuracy),
                    },
                )
        host_params = None
        host_batch_stats = None
        host_opt_state = None
        host_ema_params = None
        host_ema_batch_stats = None
        ckpt_train_state = None
        trim_host_malloc()
        print()

    print("Training complete!")
    return params, batch_stats


def train(config, *args, **kwargs):
    try:
        init_tracker(
            config,
            project=getattr(config, "trackio_project", "sinter-ssl"),
            name=getattr(config, "run_name", None),
            group=getattr(config, "run_group", None),
            trackio_dir=getattr(config, "trackio_dir", None),
        )

        (
            train_ds,
            test_ds,
            model,
            params,
            batch_stats,
            optimizer,
            opt_state,
            loss_scale,
            rng_key,
        ) = init_training(config)

        save_files(
            os.path.join("./src", "**", "*.py"), dest_dir=config.checkpoint_dir
        )

        (
            params,
            batch_stats,
            opt_state,
            loss_scale,
            rng_key,
        ) = replicate_and_shard_training_state(
            params,
            batch_stats,
            opt_state,
            loss_scale,
            rng_key,
        )

        (
            params,
            batch_stats,
        ) = run_training(
            config,
            train_ds,
            test_ds,
            model,
            params,
            batch_stats,
            optimizer,
            opt_state,
            loss_scale,
            rng_key,
        )

        weight_path = os.path.join(
            config.checkpoint_dir,
            f"{config.arch}_{config.dataset.split('/')[-1]}_ssl_model_weight.pkl",
        )
        if not config.run_final_eval:
            print("Skipping final Best-Test eval (run_final_eval=False).")
            return

        resume_from = getattr(config, "resume_from", "") or ""
        resume_best_path = (
            os.path.join(os.path.dirname(resume_from), os.path.basename(weight_path))
            if resume_from
            else ""
        )
        eval_weight_path = (
            weight_path
            if os.path.exists(weight_path)
            else (
                resume_best_path
                if resume_best_path and os.path.exists(resume_best_path)
                else (resume_from if resume_from and os.path.exists(resume_from) else None)
            )
        )
        if eval_weight_path is not None:
            best_vars, _ = load_checkpoint(eval_weight_path, weights_only=True)
            eval_model(
                config,
                test_ds,
                model,
                replicate(best_vars["params"]),
                replicate(best_vars["batch_stats"]),
                eval_name="Best-Test",
                step=config.epochs + 2,
            )
            del best_vars
        else:
            eval_model(
                config,
                test_ds,
                model,
                params,
                batch_stats,
                eval_name="Best-Test",
                step=config.epochs + 2,
            )

        ema_weight_path = weight_path.replace(".pkl", "_ema.pkl")
        resume_best_ema_path = (
            os.path.join(os.path.dirname(resume_from), os.path.basename(ema_weight_path))
            if resume_from
            else ""
        )
        resume_ema_path = ema_companion_path(resume_from) if resume_from else ""
        eval_ema_path = (
            ema_weight_path
            if os.path.exists(ema_weight_path)
            else (
                resume_best_ema_path
                if resume_best_ema_path and os.path.exists(resume_best_ema_path)
                else (
                    resume_ema_path
                    if resume_ema_path
                    and resume_ema_path != resume_from
                    and os.path.exists(resume_ema_path)
                    else None
                )
            )
        )
        if config.ema_decay > 0.0 and eval_ema_path is not None:
            best_ema_vars, _ = load_checkpoint(eval_ema_path, weights_only=True)
            eval_model(
                config,
                test_ds,
                model,
                replicate(best_ema_vars["params"]),
                replicate(best_ema_vars["batch_stats"]),
                eval_name="Best-Test-EMA",
                step=config.epochs + 3,
            )
            del best_ema_vars

    except SpikeGuardTrip:
        pass
    except KeyboardInterrupt:
        print("Training interrupted by user.")
    except Exception:
        print(traceback.format_exc())
        raise
    finally:
        finish_tracker()


model_classes = MODEL_CLASSES
