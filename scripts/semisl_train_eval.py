# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Semi-Supervised Learning & Dead-Stream / OOD Abstention Benchmark (Appendix D).

Evaluates four Semi-SL paradigms on exact stratified label splits:
  1. ``frozen_probe``: Frozen Sinter-SSL encoder + supervised linear readout,
  2. ``fixmatch``: End-to-end Softmax-Threshold FixMatch (Barron vs standard CE),
  3. ``proto_star``: Unified Euclidean Multi-Prototype + Instance Star Graph,
  4. ``proto_trimodal``: Unified Euclidean Multi-Prototype Star + Tri-Modal
     ``(z_n, rho_n, D_min)``-gated pseudo-labeling with automatic epistemic,
     aleatoric, and open-set outlier abstention.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from functools import partial

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.75")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax import linen as nn  # noqa: E402
from flax.jax_utils import replicate, unreplicate  # noqa: E402

from src.augmentations import batched_augment, normalize  # noqa: E402
from src.barron_softmax import barron_cross_entropy, barron_softmax  # noqa: E402
from src.base_config import AugmentationConfig  # noqa: E402
from src.checkpointing import build_model_from_config, load_checkpoint  # noqa: E402
from src.dataset import get_np_dataset, load_dataset  # noqa: E402
from src.semisl import (  # noqa: E402
    SemiSslOptions,
    apply_label_mask,
    auroc_and_fpr95,
    build_stratified_label_mask,
    calibrate_tau_p_for_num_classes,
    compute_euclidean_semisl_loss,
    compute_fixmatch_loss,
    compute_trimodal_confidence,
    fit_within_class_zca,
    init_subprototypes_kmeans,
    prototype_logits_from_embeddings,
)
from src.tracking import finish_tracker, init_tracker, log_metrics  # noqa: E402


def load_config_module(name: str):
    path = f"configs/{name}.py" if not name.endswith(".py") else name
    spec = importlib.util.spec_from_file_location("cfg_mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_config()


def materialize_split_arrays(ds, max_samples: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Collect ``(images_u8, labels_i32)`` from a ``tf.data.Dataset`` pass with bounded host RAM."""
    max_ram_gb = float(os.environ.get("SSL_SEMISL_MAX_RAM_GB", "24.0"))
    max_ram_bytes = int(max_ram_gb * (1024**3))
    x_buf = None
    y_buf = None
    imgs, lbls = [], []
    seen = 0
    eff_cap = int(max_samples)
    for batch in get_np_dataset(ds):
        im = np.asarray(batch["images"])
        lb = np.asarray(batch["label"])
        im = im.reshape(-1, *im.shape[-3:])
        lb = lb.reshape(-1).astype(np.int32)
        if seen == 0 and eff_cap <= 0:
            bytes_per_img = max(1, int(im.itemsize) * int(np.prod(im.shape[1:])))
            eff_cap = max(1, max_ram_bytes // bytes_per_img)
        if max_samples > 0 and x_buf is None:
            x_buf = np.empty((max_samples, *im.shape[1:]), dtype=im.dtype)
            y_buf = np.empty((max_samples,), dtype=np.int32)
        take = im.shape[0]
        if eff_cap > 0:
            take = min(take, eff_cap - seen)
        if take <= 0:
            break
        if x_buf is not None and y_buf is not None:
            x_buf[seen : seen + take] = im[:take]
            y_buf[seen : seen + take] = lb[:take]
        else:
            imgs.append(im[:take])
            lbls.append(lb[:take])
        seen += take
        if eff_cap > 0 and seen >= eff_cap:
            break
    if x_buf is not None and y_buf is not None:
        return x_buf[:seen], y_buf[:seen]
    return np.concatenate(imgs, axis=0), np.concatenate(lbls, axis=0).astype(np.int32)


def materialize_semisl_train_split(
    ds,
    *,
    label_fraction: float,
    num_classes: int,
    max_samples: int = 0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if max_samples > 0:
        x_sub, y_sub = materialize_split_arrays(ds, max_samples=max_samples)
        mask_sub = build_stratified_label_mask(
            y_sub, label_fraction, num_classes=num_classes, seed=seed
        )
        return x_sub, y_sub, mask_sub

    max_ram_gb = float(os.environ.get("SSL_SEMISL_MAX_RAM_GB", "24.0"))
    max_ram_bytes = int(max_ram_gb * (1024**3))
    imgs: list[np.ndarray] = []
    lbls: list[np.ndarray] = []
    x_buf: np.ndarray | None = None
    y_buf: np.ndarray | None = None
    cls_seen = np.zeros((max(1, num_classes),), dtype=np.int64)
    cls_in_buf = np.zeros((max(1, num_classes),), dtype=np.int64)
    rng_res = np.random.default_rng(seed + 17)
    safe_cap = 0
    total_seen = 0

    def _consume_overflow(im_rem: np.ndarray, lb_rem: np.ndarray) -> None:
        nonlocal total_seen
        assert x_buf is not None and y_buf is not None
        m = im_rem.shape[0]
        if m == 0:
            return
        idx_global = np.arange(total_seen + 1, total_seen + m + 1, dtype=np.int64)
        r_vec = rng_res.integers(0, idx_global)
        c_clipped = np.clip(lb_rem, 0, num_classes - 1)
        for j in range(m):
            c_new = int(c_clipped[j])
            cls_seen[c_new] += 1
            r = int(r_vec[j])
            need_new = (
                max(1, int(round(cls_seen[c_new] * label_fraction)))
                if 0.0 < label_fraction < 1.0
                else 0
            )
            if r >= safe_cap and cls_in_buf[c_new] < need_new:
                r = int(rng_res.integers(0, safe_cap))
            if r < safe_cap:
                c_old = int(np.clip(y_buf[r], 0, num_classes - 1))
                need_old = (
                    max(1, int(round(cls_seen[c_old] * label_fraction)))
                    if 0.0 < label_fraction < 1.0
                    else 0
                )
                if cls_in_buf[c_old] > need_old or (
                    cls_in_buf[c_new] < need_new and cls_in_buf[c_old] > 1
                ):
                    x_buf[r] = im_rem[j]
                    y_buf[r] = lb_rem[j]
                    cls_in_buf[c_old] -= 1
                    cls_in_buf[c_new] += 1
        total_seen += m

    for batch in get_np_dataset(ds):
        im = np.asarray(batch["images"])
        lb = np.asarray(batch["label"])
        im = im.reshape(-1, *im.shape[-3:])
        lb = lb.reshape(-1).astype(np.int32)
        if safe_cap == 0:
            bytes_per_img = max(1, int(im.itemsize) * int(np.prod(im.shape[1:])))
            safe_cap = max(1, max_ram_bytes // bytes_per_img)

        if x_buf is None:
            if total_seen + im.shape[0] <= safe_cap:
                imgs.append(im)
                lbls.append(lb)
                total_seen += im.shape[0]
                continue
            x_buf = np.empty((safe_cap, *im.shape[1:]), dtype=im.dtype)
            y_buf = np.empty((safe_cap,), dtype=np.int32)
            pos = 0
            while imgs:
                b_im = imgs.pop(0)
                b_lb = lbls.pop(0)
                n_b = b_im.shape[0]
                x_buf[pos : pos + n_b] = b_im
                y_buf[pos : pos + n_b] = b_lb
                pos += n_b
                del b_im, b_lb
            take = safe_cap - pos
            if take > 0:
                x_buf[pos:safe_cap] = im[:take]
                y_buf[pos:safe_cap] = lb[:take]
            total_seen = safe_cap
            c_init = np.clip(y_buf, 0, num_classes - 1)
            cls_seen = np.bincount(c_init, minlength=num_classes).astype(np.int64)
            cls_in_buf = cls_seen.copy()
            _consume_overflow(im[take:], lb[take:])
        else:
            _consume_overflow(im, lb)

    if x_buf is None:
        x_out = np.concatenate(imgs, axis=0)
        y_out = np.concatenate(lbls, axis=0).astype(np.int32)
        mask_out = build_stratified_label_mask(
            y_out, label_fraction, num_classes=num_classes, seed=seed
        )
        return x_out, y_out, mask_out

    assert y_buf is not None
    mask_out = np.zeros(safe_cap, dtype=bool)
    if label_fraction >= 1.0:
        mask_out[:] = True
    elif label_fraction > 0.0:
        rng_lbl = np.random.default_rng(seed)
        for c in range(num_classes):
            idx_c = np.flatnonzero(y_buf == c)
            if idx_c.size == 0 or cls_seen[c] <= 0:
                continue
            k_c = min(idx_c.size, max(1, int(round(cls_seen[c] * label_fraction))))
            chosen = rng_lbl.choice(idx_c, size=k_c, replace=False)
            mask_out[chosen] = True
    return x_buf, y_buf, mask_out


class LinearClassifier(nn.Module):
    num_classes: int

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        return nn.Dense(self.num_classes, dtype=jnp.float32)(x.astype(jnp.float32))


def make_weak_augs() -> AugmentationConfig:
    return AugmentationConfig(
        brightness=(0.0, 0.05),
        contrast=(0.95, 1.05),
        saturation=(0.95, 1.05),
        hue=(0.0, 0.01),
        grayscale=0.0,
        flip=0.5,
        affine=0.5,
        rotation=(-5.0, 5.0),
        translation=(-0.125, 0.125),
        shearing=(0.0, 0.0),
        scale=(0.95, 1.05),
        crop_area=(0.8, 1.0),
        crop=0.0,
        blur=0.0,
        rot90=0.0,
    )


def _preprocess_clean(x_u8: jax.Array) -> jax.Array:
    return normalize(x_u8.astype(jnp.float32) / 255.0)


def _live_pooled_features(
    backbone, variables: dict, x_norm: jax.Array, train: bool, rngs=None
) -> tuple[jax.Array, dict]:
    if train:
        (tokens, x_prenorm), mut1 = backbone.apply(
            variables,
            x_norm,
            train=True,
            method="encode_tokens",
            mutable=["batch_stats"],
            rngs=rngs or {},
        )
        new_bs = mut1.get("batch_stats", variables.get("batch_stats", {}))
    else:
        tokens, x_prenorm = backbone.apply(
            variables, x_norm, train=False, method="encode_tokens"
        )
        new_bs = variables.get("batch_stats", {})
    x_live, _rep, _tok = backbone.apply(
        {"params": variables["params"], "batch_stats": new_bs},
        tokens,
        x_prenorm,
        method="pool_tokens",
    )
    pool_mode = str(getattr(backbone, "pooling", "certainty"))
    has_cls = bool(getattr(backbone, "use_cls_token", True))
    if pool_mode == "cls":
        return tokens[:, 0, :].astype(jnp.float32), new_bs
    if pool_mode == "cls_certainty":
        cls_live = tokens[:, 0, :].astype(jnp.float32)
        return jnp.concatenate([cls_live, x_live.astype(jnp.float32)], axis=-1), new_bs
    if pool_mode == "cls_dual":
        cls_live = tokens[:, 0, :].astype(jnp.float32)
        x_mean_live = jnp.mean(tokens[:, 1:, :].astype(jnp.float32), axis=1)
        return (
            jnp.concatenate([cls_live, x_live.astype(jnp.float32), x_mean_live], axis=-1),
            new_bs,
        )
    if pool_mode in ("certainty_mean", "dual"):
        patch_toks = tokens[:, 1:, :] if has_cls else tokens
        x_mean_live = jnp.mean(patch_toks.astype(jnp.float32), axis=1)
        return jnp.concatenate([x_live.astype(jnp.float32), x_mean_live], axis=-1), new_bs
    return x_live.astype(jnp.float32), new_bs


def _semisl_features(
    backbone,
    variables: dict,
    x_norm: jax.Array,
    train: bool,
    tap: str = "encoder",
    rngs=None,
) -> tuple[jax.Array, dict]:
    if tap == "encoder":
        return _live_pooled_features(backbone, variables, x_norm, train=train, rngs=rngs)
    if tap == "ssl_head":
        if train:
            out, mut = backbone.apply(
                variables,
                x_norm,
                train=True,
                mutable=["batch_stats"],
                rngs=rngs or {},
            )
            return out[2].astype(jnp.float32), mut.get("batch_stats", {})
        out = backbone.apply(variables, x_norm, train=False)
        return out[2].astype(jnp.float32), variables.get("batch_stats", {})
    raise ValueError(f"Unknown semisl_tap: {tap!r}")


def run_semisl_experiment(args):
    cfg = load_config_module(args.config)
    if args.arch:
        cfg.arch = args.arch
    if args.vit_patch_size > 0:
        cfg.vit_patch_size = args.vit_patch_size
    if args.emb_dims > 0:
        cfg.emb_dims = args.emb_dims
    if args.pooling:
        cfg.pooling = args.pooling
    cfg.attn_softmax_mode = args.attn_softmax_mode
    cfg.compute_dtype = args.compute_dtype

    print(f"Loading dataset {cfg.dataset} ({cfg.img_size}x{cfg.img_size}, arch={cfg.arch})...")
    train_ds = load_dataset(
        split="train",
        dataset=cfg.dataset,
        img_size=cfg.img_size,
        base_size=cfg.base_size,
        batch_size=min(cfg.batch_size, 512),
        augs=None,
        seed=args.seed,
        center_crop=True,
        shuffle=False,
        drop_remainder=False,
    )
    test_ds = load_dataset(
        split="test",
        dataset=cfg.dataset,
        img_size=cfg.img_size,
        base_size=cfg.base_size,
        batch_size=min(cfg.batch_size, 512),
        augs=None,
        seed=args.seed,
        center_crop=True,
        shuffle=False,
        drop_remainder=False,
    )
    x_train, y_train_full, labeled_mask = materialize_semisl_train_split(
        train_ds,
        label_fraction=args.label_fraction,
        num_classes=cfg.num_classes,
        max_samples=args.max_train_samples,
        seed=args.seed,
    )
    x_test, y_test = materialize_split_arrays(test_ds, max_samples=args.max_test_samples)

    y_train_masked = apply_label_mask(y_train_full, labeled_mask)
    x_labeled = x_train[labeled_mask]
    y_labeled = y_train_full[labeled_mask]
    n_labeled = int(labeled_mask.sum())
    print(
        f"Stratified split: {n_labeled}/{len(y_train_full)} labeled "
        f"({100.0 * n_labeled / max(len(y_train_full), 1):.2f}%, {cfg.num_classes} classes)."
    )

    x_ood = None
    if args.ood_dataset:
        ood_ds = load_dataset(
            split="test",
            dataset=args.ood_dataset,
            img_size=cfg.img_size,
            base_size=cfg.base_size,
            batch_size=min(cfg.batch_size, 512),
            augs=None,
            seed=args.seed,
            center_crop=True,
            shuffle=False,
            drop_remainder=False,
        )
        x_ood, _ = materialize_split_arrays(ood_ds, max_samples=min(2000, len(x_test)))

    rng_np = np.random.default_rng(args.seed + 999)
    n_bg = min(1000, len(x_test))
    mean_rgb = np.mean(x_test[:n_bg], axis=(1, 2), keepdims=True)
    x_bg = np.clip(
        mean_rgb + rng_np.normal(0.0, 6.0, size=(n_bg, *x_test.shape[1:])), 0, 255
    ).astype(np.uint8)

    if args.weights:
        ckpt_peek, meta = load_checkpoint(args.weights, weights_only=True)
        if meta:
            if not args.arch and meta.get("arch") is not None:
                cfg.arch = meta["arch"]
            if args.vit_patch_size <= 0 and meta.get("vit_patch_size") is not None:
                cfg.vit_patch_size = int(meta["vit_patch_size"])
            if args.emb_dims <= 0 and meta.get("emb_dims") is not None:
                cfg.emb_dims = int(meta["emb_dims"])
            if not args.pooling and meta.get("pooling") is not None:
                cfg.pooling = meta["pooling"]
            for mk in (
                "mlp_head_hidden_dim",
                "pos_embed_interpolate",
                "use_cls_token",
                "cls_mask_patch_queries",
                "cls_loss_weight",
                "roi_align_weight",
            ):
                if mk in meta and meta[mk] is not None and hasattr(cfg, mk):
                    setattr(cfg, mk, meta[mk])
            if "img_size" in meta and meta["img_size"] is not None:
                cfg._train_img_size = int(meta["img_size"])
            if (
                not getattr(args, "_explicit_attn_mode", False)
                and meta.get("attn_softmax_mode") is not None
            ):
                cfg.attn_softmax_mode = meta["attn_softmax_mode"]
        semisl_params_hint = ckpt_peek.get("params")
    else:
        ckpt_peek = None
        semisl_params_hint = None

    if getattr(args, "use_cls_token", None) is not None:
        cfg.use_cls_token = bool(args.use_cls_token)
    if getattr(args, "cls_mask_patch_queries", None) is not None:
        cfg.cls_mask_patch_queries = bool(args.cls_mask_patch_queries)

    backbone = build_model_from_config(
        cfg, num_classes_override=cfg.num_classes, params_hint=semisl_params_hint
    )
    rng = jax.random.PRNGKey(args.seed)
    rng, k_init, k_drop, k_proto, k_cls = jax.random.split(rng, 5)

    @partial(jax.pmap, axis_name="batch")
    def _init_pmap(ki, kd):
        dummy = jnp.ones((2, cfg.img_size, cfg.img_size, 3), dtype=jnp.float32)
        return backbone.init({"params": ki, "dropout": kd}, dummy, train=True)

    init_vars = unreplicate(_init_pmap(k_init[None], k_drop[None]))
    init_params = dict(init_vars["params"])
    init_batch_stats = dict(init_vars.get("batch_stats", {}))

    if ckpt_peek is not None:
        print(f"Initializing backbone from pretrained Sinter-SSL checkpoint: {args.weights}")
        loaded_p = ckpt_peek["params"]
        copied = 0
        for k in list(init_params.keys()):
            if k in loaded_p:
                if jax.tree.structure(init_params[k]) == jax.tree.structure(loaded_p[k]) and all(
                    a.shape == b.shape
                    for a, b in zip(jax.tree.leaves(init_params[k]), jax.tree.leaves(loaded_p[k]))
                ):
                    init_params[k] = loaded_p[k]
                    copied += 1
        loaded_bs = ckpt_peek.get("batch_stats", {})
        for k in list(init_batch_stats.keys()):
            if k in loaded_bs:
                if jax.tree.structure(init_batch_stats[k]) == jax.tree.structure(loaded_bs[k]) and all(
                    a.shape == b.shape
                    for a, b in zip(
                        jax.tree.leaves(init_batch_stats[k]),
                        jax.tree.leaves(loaded_bs[k]),
                    )
                ):
                    init_batch_stats[k] = loaded_bs[k]
        print(f"Loaded {copied}/{len(init_params)} top-level parameter groups from checkpoint.")
        del ckpt_peek

    if args.use_trackio:
        init_tracker(
            config=args,
            project=args.project,
            name=args.run_name or None,
            default_name=f"semisl-{args.method}-lbl{args.label_fraction}-{args.ce_mode}",
            group=args.run_group or f"semisl-{args.config}-{args.label_fraction}",
            config_dict=vars(args),
        )

    try:
        strong_augs = cfg.augs
        weak_augs = make_weak_augs()
        bs = args.batch_size
        steps_per_epoch = max(1, len(x_train) // bs)
        total_steps = args.epochs * steps_per_epoch

        if args.method == "frozen_probe":
            result = _train_frozen_probe(
                backbone, init_params, init_batch_stats,
                x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
                cfg, args, k_cls,
            )
        elif args.method == "fixmatch":
            result = _train_fixmatch(
                backbone, init_params, init_batch_stats,
                x_train, y_train_masked, x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
                weak_augs, strong_augs, cfg, args, rng, total_steps, steps_per_epoch,
            )
        elif args.method in ("proto_star", "proto_trimodal"):
            result = _train_euclidean_semisl(
                backbone, init_params, init_batch_stats,
                x_train, y_train_masked, x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
                weak_augs, strong_augs, cfg, args, rng, k_proto, total_steps, steps_per_epoch,
                use_trimodal=(args.method == "proto_trimodal"),
            )
        else:
            raise ValueError(f"Unknown method: {args.method}")

        result["method"] = args.method
        result["label_fraction"] = args.label_fraction
        result["n_labeled"] = n_labeled
        result["ce_mode"] = args.ce_mode
        result["semisl_tap"] = getattr(args, "semisl_tap", "encoder")
        result["use_cls_token"] = bool(getattr(backbone, "use_cls_token", True))
        result["cls_mask_patch_queries"] = bool(
            getattr(backbone, "cls_mask_patch_queries", True)
        )
        if args.use_trackio:
            log_metrics(
                {
                    f"final/{k}": v
                    for k, v in result.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool)
                }
            )

        if args.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            tmp_json = f"{args.output_json}.tmp.{os.getpid()}"
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            os.replace(tmp_json, args.output_json)
            print(f"Saved Semi-SL result summary to {args.output_json}")
        return result
    finally:
        if args.use_trackio:
            finish_tracker()


def _train_frozen_probe(
    backbone, params, batch_stats,
    x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
    cfg, args, rng_key,
) -> dict:
    variables = {"params": params, "batch_stats": batch_stats}

    @jax.jit
    def extract_feat(x_u8):
        out = backbone.apply(variables, _preprocess_clean(x_u8), train=False)
        return out[0].astype(jnp.float32)

    def extract_all(arr_u8, chunk=256):
        return np.concatenate(
            [
                np.asarray(extract_feat(jnp.asarray(arr_u8[i : i + chunk])))
                for i in range(0, len(arr_u8), chunk)
            ],
            axis=0,
        )

    t0 = time.time()
    f_train = extract_all(x_labeled)
    f_test = extract_all(x_test)
    mu = f_train.mean(axis=0, keepdims=True)
    sd = f_train.std(axis=0, keepdims=True) + 1e-6
    f_train_n = (f_train - mu) / sd
    f_test_n = (f_test - mu) / sd

    clf = LinearClassifier(num_classes=cfg.num_classes)
    clf_params = clf.init(rng_key, jnp.ones((1, f_train.shape[-1]), dtype=jnp.float32))["params"]
    probe_epochs = max(100, args.epochs * 2)
    probe_bs = min(256, len(f_train_n))
    steps = max(1, len(f_train_n) // probe_bs) * probe_epochs
    sched = optax.cosine_decay_schedule(init_value=1e-2, decay_steps=steps, alpha=0.01)
    tx = optax.adamw(sched, weight_decay=1e-3)
    opt_state = tx.init(clf_params)
    ce_mode = args.ce_mode

    @jax.jit
    def probe_step(p, s, xb, yb):
        def loss_fn(pp):
            logits = clf.apply({"params": pp}, xb)
            if ce_mode == "barron":
                return jnp.mean(barron_cross_entropy(logits, yb))
            return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, yb))

        loss, grads = jax.value_and_grad(loss_fn)(p)
        updates, s_new = tx.update(grads, s, p)
        return optax.apply_updates(p, updates), s_new, loss

    rng_np = np.random.default_rng(args.seed)
    for _ in range(probe_epochs):
        perm = rng_np.permutation(len(f_train_n))
        for i in range(0, len(f_train_n), probe_bs):
            idx = perm[i : i + probe_bs]
            clf_params, opt_state, _ = probe_step(
                clf_params, opt_state, jnp.asarray(f_train_n[idx]), jnp.asarray(y_labeled[idx])
            )

    test_logits = np.asarray(clf.apply({"params": clf_params}, jnp.asarray(f_test_n)))
    acc_top1 = float(np.mean(np.argmax(test_logits, axis=-1) == y_test))
    top5 = np.argsort(test_logits, axis=-1)[:, -5:]
    acc_top5 = float(np.mean(np.any(top5 == y_test[:, None], axis=-1)))

    probs_fn = barron_softmax if ce_mode == "barron" else jax.nn.softmax
    id_conf = np.max(np.asarray(probs_fn(jnp.asarray(test_logits), axis=-1)), axis=-1)

    bg_feats = (extract_all(x_bg) - mu) / sd
    bg_logits = clf.apply({"params": clf_params}, jnp.asarray(bg_feats))
    bg_conf = np.max(np.asarray(probs_fn(bg_logits, axis=-1)), axis=-1)
    bg_metrics = auroc_and_fpr95(id_conf, bg_conf)

    out = {
        "test_top1": acc_top1,
        "test_top5": acc_top5,
        "bg_auroc": bg_metrics["auroc"],
        "bg_fpr95": bg_metrics["fpr95"],
        "wall_sec": time.time() - t0,
    }
    if x_ood is not None:
        ood_feats = (extract_all(x_ood) - mu) / sd
        ood_logits = clf.apply({"params": clf_params}, jnp.asarray(ood_feats))
        ood_conf = np.max(np.asarray(probs_fn(ood_logits, axis=-1)), axis=-1)
        ood_m = auroc_and_fpr95(id_conf, ood_conf)
        out["ood_auroc"] = ood_m["auroc"]
        out["ood_fpr95"] = ood_m["fpr95"]
    print(f"[frozen_probe] top1={acc_top1*100:.2f}% | top5={acc_top5*100:.2f}% | bg_auroc={out['bg_auroc']:.4f}")
    return out


def _sample_semisl_batch(
    rng_np: np.random.Generator,
    x_all: np.ndarray,
    y_masked: np.ndarray,
    x_labeled: np.ndarray,
    y_labeled: np.ndarray,
    batch_size: int,
    labeled_per_batch: int,
) -> tuple[np.ndarray, np.ndarray]:
    l_idx = rng_np.choice(
        len(x_labeled), size=labeled_per_batch, replace=(len(x_labeled) < labeled_per_batch)
    )
    u_size = batch_size - labeled_per_batch
    u_idx = rng_np.choice(len(x_all), size=u_size, replace=(len(x_all) < u_size))
    return (
        np.concatenate([x_labeled[l_idx], x_all[u_idx]], axis=0),
        np.concatenate([y_labeled[l_idx], y_masked[u_idx]], axis=0),
    )


def _train_fixmatch(
    backbone, init_params, init_batch_stats,
    x_train, y_train_masked, x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
    weak_augs, strong_augs, cfg, args, rng, total_steps, steps_per_epoch,
) -> dict:
    clf = LinearClassifier(num_classes=cfg.num_classes)
    rng, k_clf = jax.random.split(rng)
    feat_sample, _ = _live_pooled_features(
        backbone,
        {"params": init_params, "batch_stats": init_batch_stats},
        jnp.ones((1, cfg.img_size, cfg.img_size, 3), dtype=jnp.float32),
        train=False,
    )
    clf_params = clf.init(k_clf, jnp.ones((1, int(feat_sample.shape[-1])), dtype=jnp.float32))["params"]

    full_params = {"backbone": init_params, "clf": clf_params}
    batch_stats = init_batch_stats

    warmup = min(5 * steps_per_epoch, max(1, total_steps // 10))
    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=args.lr * 0.01,
    )
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=args.fixmatch_wd))
    opt_state = tx.init(full_params)
    n_strong = max(1, args.views - 1)
    ce_mode = args.ce_mode
    tau = args.fixmatch_threshold

    dev0 = jax.local_devices()[:1]
    p_params = replicate(full_params, devices=dev0)
    p_bs = replicate(batch_stats, devices=dev0)
    p_opt = replicate(opt_state, devices=dev0)

    @partial(jax.pmap, axis_name="batch", devices=dev0)
    def train_step(p, bs_state, o_state, x_u8, y_batch, step_key):
        k_w, k_s, k_d = jax.random.split(step_key, 3)
        xw = normalize(batched_augment(x_u8, k_w, weak_augs, 1, cfg.img_size))
        xs = normalize(batched_augment(x_u8, k_s, strong_augs, n_strong, cfg.img_size))
        views = jnp.concatenate([xw, xs], axis=1)
        N, V, H, W, C_ch = views.shape
        flat = views.reshape(N * V, H, W, C_ch)

        def loss_fn(pp):
            pooled_flat, new_bs = _live_pooled_features(
                backbone,
                {"params": pp["backbone"], "batch_stats": bs_state},
                flat,
                train=True,
                rngs={"dropout": k_d},
            )
            pooled = pooled_flat.reshape(N, V, -1)
            logits = clf.apply({"params": pp["clf"]}, pooled)
            loss, metrics = compute_fixmatch_loss(
                logits, y_batch, confidence_threshold=tau, unsup_weight=1.0, ce_mode=ce_mode
            )
            return loss, (new_bs, metrics)

        (_loss, (new_bs, metrics)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
        updates, new_o = tx.update(grads, o_state, p)
        return optax.apply_updates(p, updates), new_bs, new_o, metrics

    @jax.jit
    def eval_batch(p, bs_state, x_u8):
        feats, _ = _live_pooled_features(
            backbone, {"params": p["backbone"], "batch_stats": bs_state}, _preprocess_clean(x_u8), train=False
        )
        logits = clf.apply({"params": p["clf"]}, feats)
        probs = barron_softmax(logits, axis=-1) if ce_mode == "barron" else jax.nn.softmax(logits, axis=-1)
        return logits, jnp.max(probs, axis=-1)

    rng_np = np.random.default_rng(args.seed)
    labeled_per_batch = max(16, args.batch_size // 4)
    t0 = time.time()
    best_top1, top1 = 0.0, 0.0
    all_lg, id_conf, mean_m = None, None, {}

    for ep in range(1, args.epochs + 1):
        ep_metrics = []
        for _ in range(steps_per_epoch):
            rng, sk = jax.random.split(rng)
            xb, yb = _sample_semisl_batch(
                rng_np, x_train, y_train_masked, x_labeled, y_labeled, args.batch_size, labeled_per_batch
            )
            p_params, p_bs, p_opt, m = train_step(
                p_params, p_bs, p_opt, jnp.asarray(xb)[None], jnp.asarray(yb)[None], sk[None]
            )
            ep_metrics.append({k: float(v[0]) for k, v in m.items()})

        if ep % args.eval_every == 0 or ep == args.epochs:
            cur_p = unreplicate(p_params)
            cur_bs = unreplicate(p_bs)
            logits_list, conf_list = [], []
            for i in range(0, len(x_test), 256):
                lg, cf = eval_batch(cur_p, cur_bs, jnp.asarray(x_test[i : i + 256]))
                logits_list.append(np.asarray(lg))
                conf_list.append(np.asarray(cf))
            all_lg = np.concatenate(logits_list, axis=0)
            id_conf = np.concatenate(conf_list, axis=0)
            top1 = float(np.mean(np.argmax(all_lg, axis=-1) == y_test))
            best_top1 = max(best_top1, top1)
            mean_m = {k: float(np.mean([x[k] for x in ep_metrics])) for k in ep_metrics[0]}
            mean_m["eval/top1"] = top1
            if args.use_trackio:
                log_metrics(mean_m, step=ep)
            print(
                f"[fixmatch/{ce_mode}] ep {ep:3d}/{args.epochs} | loss={mean_m['loss_total']:.4f} | "
                f"accept={mean_m['pseudo_accept_rate']*100:.1f}% | top1={top1*100:.2f}%"
            )

    cur_p = unreplicate(p_params)
    cur_bs = unreplicate(p_bs)
    top5 = np.argsort(all_lg, axis=-1)[:, -5:]
    top5_acc = float(np.mean(np.any(top5 == y_test[:, None], axis=-1)))

    bg_conf = np.concatenate(
        [np.asarray(eval_batch(cur_p, cur_bs, jnp.asarray(x_bg[i : i + 256]))[1]) for i in range(0, len(x_bg), 256)],
        axis=0,
    )
    bg_m = auroc_and_fpr95(id_conf, bg_conf)
    out = {
        "test_top1": top1,
        "best_top1": best_top1,
        "test_top5": top5_acc,
        "pseudo_accept_rate": mean_m.get("pseudo_accept_rate", 0.0),
        "bg_auroc": bg_m["auroc"],
        "bg_fpr95": bg_m["fpr95"],
        "wall_sec": time.time() - t0,
    }
    if x_ood is not None:
        ood_conf = np.concatenate(
            [np.asarray(eval_batch(cur_p, cur_bs, jnp.asarray(x_ood[i : i + 256]))[1]) for i in range(0, len(x_ood), 256)],
            axis=0,
        )
        ood_m = auroc_and_fpr95(id_conf, ood_conf)
        out["ood_auroc"] = ood_m["auroc"]
        out["ood_fpr95"] = ood_m["fpr95"]
    return out


def _train_euclidean_semisl(
    backbone, init_params, init_batch_stats,
    x_train, y_train_masked, x_labeled, y_labeled, x_test, y_test, x_ood, x_bg,
    weak_augs, strong_augs, cfg, args, rng, k_proto, total_steps, steps_per_epoch,
    use_trimodal: bool,
) -> dict:
    del k_proto
    init_vars = {"params": init_params, "batch_stats": init_batch_stats}
    semisl_tap = getattr(args, "semisl_tap", "encoder")
    whitening = getattr(args, "whitening", "zca")
    num_subprototypes = max(1, int(getattr(args, "num_subprototypes", 4)))
    raw_prior = float(getattr(args, "subproto_prior_strength", 0.0))
    prior_strength = (
        raw_prior
        if raw_prior > 0.0
        else max(
            6.0,
            1.5 * float(len(y_labeled)) / float(max(cfg.num_classes * num_subprototypes, 1)),
        )
    )

    @jax.jit
    def init_ssl_emb(x_u8):
        feat, _ = _semisl_features(
            backbone, init_vars, _preprocess_clean(x_u8), train=False, tap=semisl_tap
        )
        return feat

    lbl_embs = np.concatenate(
        [np.asarray(init_ssl_emb(jnp.asarray(x_labeled[i : i + 256]))) for i in range(0, len(x_labeled), 256)],
        axis=0,
    )
    if whitening == "zca":
        mu_zca, w_zca = fit_within_class_zca(
            lbl_embs, y_labeled, num_classes=cfg.num_classes
        )
        lbl_embs_proj = (lbl_embs - mu_zca[None, :]) @ w_zca
        mu_zca_j = jnp.asarray(mu_zca, dtype=jnp.float32)
        w_zca_j = jnp.asarray(w_zca, dtype=jnp.float32)

        def project_feat(feat: jax.Array) -> jax.Array:
            return (feat.astype(jnp.float32) - mu_zca_j[None, :]) @ w_zca_j

    elif whitening == "none":
        lbl_embs_proj = lbl_embs

        def project_feat(feat: jax.Array) -> jax.Array:
            return feat.astype(jnp.float32)

    else:
        raise ValueError(f"Unknown whitening mode: {whitening!r}")

    proto_init = init_subprototypes_kmeans(
        lbl_embs_proj,
        y_labeled,
        num_classes=cfg.num_classes,
        num_subprototypes=num_subprototypes,
        seed=args.seed,
        prior_strength=prior_strength,
    )
    bary_init = proto_init.mean(axis=1, keepdims=True)
    resid_init = proto_init - bary_init
    prev_km_offsets = resid_init.copy()

    def _compose_prototypes(p_dict: dict) -> jax.Array:
        resid = p_dict["proto_resid"]
        return p_dict["proto_bary"] + (resid - jnp.mean(resid, axis=1, keepdims=True))

    full_params = {
        "backbone": init_params,
        "proto_bary": jnp.asarray(bary_init, dtype=jnp.float32),
        "proto_resid": jnp.asarray(resid_init, dtype=jnp.float32),
    }

    warmup = min(2 * steps_per_epoch, max(1, total_steps // 10))
    auto_bb_mult = (
        min(0.40, 0.20 + 1.8 * float(args.label_fraction))
        if use_trimodal
        else min(0.32, 0.08 + 2.2 * float(args.label_fraction))
    )
    bb_mult = (
        args.backbone_lr_mult
        if args.backbone_lr_mult > 0.0
        else (auto_bb_mult if args.weights else 1.0)
    )
    proto_mult_arg = float(getattr(args, "proto_lr_mult", 0.0))
    default_proto_mult = 1.0 if (not args.weights or use_trimodal) else max(bb_mult, 0.35)
    proto_mult = proto_mult_arg if proto_mult_arg > 0.0 else default_proto_mult
    resid_mult = 0.05 * proto_mult
    proto_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * proto_mult * 0.1,
        peak_value=args.lr * proto_mult,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=args.lr * proto_mult * 0.01,
    )
    resid_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * resid_mult * 0.1,
        peak_value=args.lr * resid_mult,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=args.lr * resid_mult * 0.01,
    )
    bb_sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * bb_mult * 0.1,
        peak_value=args.lr * bb_mult,
        warmup_steps=warmup,
        decay_steps=max(total_steps, warmup + 1),
        end_value=args.lr * bb_mult * 0.01,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {
                "backbone": optax.adamw(bb_sched, weight_decay=0.0),
                "proto_bary": optax.adamw(proto_sched, weight_decay=0.0),
                "proto_resid": optax.adamw(resid_sched, weight_decay=0.0),
            },
            {
                "backbone": "backbone",
                "proto_bary": "proto_bary",
                "proto_resid": "proto_resid",
            },
        ),
    )
    opt_state = tx.init(full_params)

    n_student_views = max(2, args.views)
    n_stu_weak = 1
    n_stu_strong = max(1, n_student_views - n_stu_weak)
    n_ema_weak = max(2, n_stu_weak)
    teacher_views = n_stu_weak if n_student_views >= 2 else 0

    raw_dist_temp = float(getattr(args, "proto_dist_temp", 0.0))
    eff_dist_temp = (
        raw_dist_temp
        if raw_dist_temp > 0.0
        else float(6.5 * (1.0 + np.log10(max(float(cfg.num_classes) / 100.0, 1.0))))
    )
    raw_tau_p = float(getattr(args, "tau_p", -1.0))
    eff_tau_p = (
        raw_tau_p
        if raw_tau_p >= 0.0
        else calibrate_tau_p_for_num_classes(0.82, cfg.num_classes, ref_classes=100)
    )
    raw_star_w = float(getattr(args, "star_loss_weight", 0.15))
    eff_star_w = raw_star_w if use_trimodal else max(raw_star_w, 0.50)
    raw_sub_temp = float(getattr(args, "subproto_temp", 0.0))
    eff_subproto_temp = raw_sub_temp if raw_sub_temp > 0.0 else eff_dist_temp

    semisl_opts = SemiSslOptions(
        num_classes=cfg.num_classes,
        num_subprototypes=num_subprototypes,
        subproto_temp=eff_subproto_temp,
        subproto_shrinkage=float(getattr(args, "subproto_shrinkage", 0.35)),
        student_submode_scale=float(getattr(args, "student_submode_scale", 0.0)),
        proto_div_weight=float(getattr(args, "proto_div_weight", 0.01)),
        proto_div_sigma_sq=float(getattr(args, "proto_div_sigma_sq", 0.02)),
        proto_tether_weight=float(getattr(args, "proto_tether_weight", 0.25)),
        proto_em_weight=float(getattr(args, "proto_em_weight", 0.15)),
        proto_em_unlabeled_scale=0.0,
        proto_barrier_weight=float(getattr(args, "proto_barrier_weight", 0.02)),
        teacher_views=teacher_views,
        star_loss_weight=eff_star_w,
        center_loss_weight=float(getattr(args, "center_loss_weight", 0.50)),
        mag_gate_mode=args.mag_gate_mode,
        mag_gate_cmax=0.5,
        pos_scale_mode="inv_m",
        ssl_bce_mode="barron" if args.ce_mode == "barron" else "legacy",
        ce_mode=args.ce_mode,
        sup_ce_weight=args.sup_ce_weight,
        pseudo_ce_weight=float(getattr(args, "pseudo_ce_weight", 1.0)),
        proto_dist_temp=eff_dist_temp,
        use_supcon_links=True,
        use_trimodal_pseudolabel=use_trimodal,
        scale_normalize=True,
        tau_z=args.tau_z,
        tau_rho=args.tau_rho,
        r_capture=args.r_capture,
        tau_p=eff_tau_p,
        radial_gamma=float(getattr(args, "radial_gamma", 2.0)),
        posterior_power=float(getattr(args, "posterior_power", 0.50)),
        pseudo_weight=args.pseudo_weight,
    )
    dev0 = jax.local_devices()[:1]
    synced_protos_j = jnp.asarray(proto_init, dtype=jnp.float32)
    p_params = replicate(full_params, devices=dev0)
    p_bs = replicate(init_batch_stats, devices=dev0)
    p_ema_p = replicate(full_params, devices=dev0)
    p_ema_bs = replicate(init_batch_stats, devices=dev0)
    p_prior = replicate(synced_protos_j, devices=dev0)
    p_opt = replicate(opt_state, devices=dev0)

    @partial(jax.pmap, axis_name="batch", devices=dev0)
    def train_step(
        p, bs_state, ep_p, ep_bs, prior_p, o_state, x_u8, y_batch, step_key, active_pseudo
    ):
        k_w, k_s, k_drop = jax.random.split(step_key, 3)
        xw = normalize(batched_augment(x_u8, k_w, weak_augs, n_ema_weak, cfg.img_size))
        xs = normalize(batched_augment(x_u8, k_s, strong_augs, n_stu_strong, cfg.img_size))
        stu_views = jnp.concatenate([xw[:, :n_stu_weak], xs], axis=1)
        N, V, H, W, C_ch = stu_views.shape
        flat = stu_views.reshape(N * V, H, W, C_ch)

        teacher_flat, _ = _semisl_features(
            backbone,
            {"params": ep_p["backbone"], "batch_stats": ep_bs},
            xw.reshape(N * n_ema_weak, H, W, C_ch),
            train=False,
            tap=semisl_tap,
        )
        teacher_emb = jax.lax.stop_gradient(
            project_feat(teacher_flat).reshape(N, n_ema_weak, -1)
        )
        teacher_protos = jax.lax.stop_gradient(prior_p)

        def loss_fn(pp):
            ssl_flat, new_bs = _semisl_features(
                backbone,
                {"params": pp["backbone"], "batch_stats": bs_state},
                flat,
                train=True,
                tap=semisl_tap,
                rngs={"dropout": k_drop},
            )
            ssl_emb = project_feat(ssl_flat).reshape(N, V, -1)
            loss, metrics = compute_euclidean_semisl_loss(
                ssl_emb,
                y_batch,
                _compose_prototypes(pp),
                options=semisl_opts,
                pseudo_active=active_pseudo,
                teacher_emb=teacher_emb,
                teacher_prototypes=teacher_protos,
                prior_prototypes=prior_p,
            )
            return loss, (new_bs, metrics)

        (_loss, (new_bs, metrics)), grads = jax.value_and_grad(loss_fn, has_aux=True)(p)
        updates, new_o = tx.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        decay = 0.995
        new_ep_p = jax.tree.map(lambda e, cur: decay * e + (1.0 - decay) * cur, ep_p, new_p)
        new_ep_bs = jax.tree.map(lambda e, cur: decay * e + (1.0 - decay) * cur, ep_bs, new_bs)
        return new_p, new_bs, new_ep_p, new_ep_bs, new_o, metrics

    @jax.jit
    def eval_proto_and_trimodal(p, bs_state, eval_protos, x_u8, eval_key):
        clean_raw, _ = _semisl_features(
            backbone,
            {"params": p["backbone"], "batch_stats": bs_state},
            _preprocess_clean(x_u8),
            train=False,
            tap=semisl_tap,
        )
        clean_emb = project_feat(clean_raw)
        logits, _ = prototype_logits_from_embeddings(
            clean_emb,
            eval_protos,
            dist_temp=semisl_opts.proto_dist_temp,
            subproto_temp=semisl_opts.subproto_temp,
            ce_mode=semisl_opts.ce_mode,
            scale_normalize=semisl_opts.scale_normalize,
        )
        aug2 = normalize(batched_augment(x_u8, eval_key, weak_augs, 2, cfg.img_size))
        B = x_u8.shape[0]
        emb2_raw, _ = _semisl_features(
            backbone,
            {"params": p["backbone"], "batch_stats": bs_state},
            aug2.reshape(B * 2, cfg.img_size, cfg.img_size, 3),
            train=False,
            tap=semisl_tap,
        )
        emb2 = project_feat(emb2_raw).reshape(B, 2, -1)
        emb3 = jnp.concatenate([clean_emb[:, None, :], emb2], axis=1)
        tri = compute_trimodal_confidence(
            emb3,
            eval_protos,
            mag_gate_mode=semisl_opts.mag_gate_mode,
            mag_gate_z0=semisl_opts.mag_gate_z0,
            mag_gate_width=semisl_opts.mag_gate_width,
            mag_gate_cmax=semisl_opts.mag_gate_cmax,
            tau_z=semisl_opts.tau_z,
            tau_rho=semisl_opts.tau_rho,
            r_capture=semisl_opts.r_capture,
            tau_p=semisl_opts.tau_p,
            dist_temp=semisl_opts.proto_dist_temp,
            subproto_temp=semisl_opts.subproto_temp,
            radial_gamma=semisl_opts.radial_gamma,
            posterior_power=semisl_opts.posterior_power,
            ce_mode=semisl_opts.ce_mode,
            scale_normalize=semisl_opts.scale_normalize,
        )
        return logits, tri["confidence_score"], tri["z_mean"], tri["min_proto_dist"]

    @jax.jit
    def extract_clean_proj(b_params, b_bs, x_u8):
        raw, _ = _semisl_features(
            backbone,
            {"params": b_params, "batch_stats": b_bs},
            _preprocess_clean(x_u8),
            train=False,
            tap=semisl_tap,
        )
        return project_feat(raw)

    rng_np = np.random.default_rng(args.seed)
    max_sync_lbl = max(5000, 32 * int(cfg.num_classes))
    if len(x_labeled) > max_sync_lbl:
        sync_idx = rng_np.choice(len(x_labeled), size=max_sync_lbl, replace=False)
        x_lbl_sync, y_lbl_sync = x_labeled[sync_idx], y_labeled[sync_idx]
    else:
        x_lbl_sync, y_lbl_sync = x_labeled, y_labeled
    min_lbl_frac = 0.125 if use_trimodal else 0.0625
    labeled_per_batch = min(
        64, max(16, int(round(args.batch_size * max(2.5 * args.label_fraction, min_lbl_frac))))
    )
    pl_warmup_epochs = min(2, max(1, args.epochs // 10))
    t0 = time.time()
    best_top1, top1 = 0.0, 0.0
    all_lg, id_conf, mean_m = None, None, {}
    tag = f"{'proto_trimodal' if use_trimodal else 'proto_star'}/K={num_subprototypes}"

    for ep in range(1, args.epochs + 1):
        active_pl = jnp.asarray([bool(use_trimodal and (ep > pl_warmup_epochs))])
        ep_metrics = []
        for _ in range(steps_per_epoch):
            rng, sk = jax.random.split(rng)
            xb, yb = _sample_semisl_batch(
                rng_np, x_train, y_train_masked, x_labeled, y_labeled, args.batch_size, labeled_per_batch
            )
            p_params, p_bs, p_ema_p, p_ema_bs, p_opt, m = train_step(
                p_params,
                p_bs,
                p_ema_p,
                p_ema_bs,
                p_prior,
                p_opt,
                jnp.asarray(xb)[None],
                jnp.asarray(yb)[None],
                sk[None],
                active_pl,
            )
            ep_metrics.append({k: float(v[0]) for k, v in m.items()})

        if len(x_lbl_sync) > 0:
            cur_ep = unreplicate(p_ema_p)
            cur_ebs = unreplicate(p_ema_bs)
            ema_lbl_proj = np.concatenate(
                [
                    np.asarray(
                        extract_clean_proj(
                            cur_ep["backbone"], cur_ebs, jnp.asarray(x_lbl_sync[i : i + 256])
                        )
                    )
                    for i in range(0, len(x_lbl_sync), 256)
                ],
                axis=0,
            )
            km_p = init_subprototypes_kmeans(
                ema_lbl_proj,
                y_lbl_sync,
                num_classes=cfg.num_classes,
                num_subprototypes=num_subprototypes,
                seed=args.seed,
                n_iters=10,
                prior_strength=prior_strength,
                init_offsets=prev_km_offsets if num_subprototypes > 1 else None,
            )
            cls_bary = km_p.mean(axis=1, keepdims=True)
            prev_km_offsets = km_p - cls_bary
            cls_bary_j = jnp.asarray(cls_bary, dtype=jnp.float32)
            ema_bary = cur_ep["proto_bary"]
            cls_sq = jnp.mean(jnp.square(cls_bary_j))
            bary_sq = jnp.mean(jnp.square(ema_bary))
            scale_g = jnp.sqrt((cls_sq + 1e-8) / (bary_sq + 1e-8))
            bary_manifold = 0.65 * cls_bary_j + 0.35 * (ema_bary * scale_g)
            resid_j = jnp.asarray(prev_km_offsets, dtype=jnp.float32)
            synced_protos_j = bary_manifold + resid_j
            p_prior = replicate(synced_protos_j, devices=dev0)
            if num_subprototypes > 1:
                cur_sp = unreplicate(p_params)
                p_params = replicate({**cur_sp, "proto_resid": resid_j}, devices=dev0)

        if ep % args.eval_every == 0 or ep == args.epochs:
            cur_p = unreplicate(p_ema_p)
            cur_bs = unreplicate(p_ema_bs)
            lg_list, cf_list = [], []
            for i in range(0, len(x_test), 256):
                rng, ek = jax.random.split(rng)
                lg, cf, _, _ = eval_proto_and_trimodal(
                    cur_p, cur_bs, synced_protos_j, jnp.asarray(x_test[i : i + 256]), ek
                )
                lg_list.append(np.asarray(lg))
                cf_list.append(np.asarray(cf))
            all_lg = np.concatenate(lg_list, axis=0)
            id_conf = np.concatenate(cf_list, axis=0)
            top1 = float(np.mean(np.argmax(all_lg, axis=-1) == y_test))
            best_top1 = max(best_top1, top1)
            mean_m = {k: float(np.mean([x[k] for x in ep_metrics])) for k in ep_metrics[0]}
            mean_m["eval/top1"] = top1
            if args.use_trackio:
                log_metrics(mean_m, step=ep)
            print(
                f"[{tag}] ep {ep:3d}/{args.epochs} | loss={mean_m['loss_total']:.4f} | "
                f"accept={mean_m['pseudo_accept_rate']*100:.1f}% | top1={top1*100:.2f}%",
                flush=True,
            )

    cur_p = unreplicate(p_ema_p)
    cur_bs = unreplicate(p_ema_bs)
    top5 = np.argsort(all_lg, axis=-1)[:, -5:]
    top5_acc = float(np.mean(np.any(top5 == y_test[:, None], axis=-1)))

    bg_confs = []
    for i in range(0, len(x_bg), 256):
        rng, ek = jax.random.split(rng)
        _, cf_bg, _, _ = eval_proto_and_trimodal(
            cur_p, cur_bs, synced_protos_j, jnp.asarray(x_bg[i : i + 256]), ek
        )
        bg_confs.append(np.asarray(cf_bg))
    bg_m = auroc_and_fpr95(id_conf, np.concatenate(bg_confs, axis=0))

    out = {
        "test_top1": top1,
        "best_top1": best_top1,
        "test_top5": top5_acc,
        "num_subprototypes": num_subprototypes,
        "whitening": whitening,
        "tau_p_effective": eff_tau_p,
        "proto_dist_temp_effective": eff_dist_temp,
        "subproto_spread_mean": mean_m.get("subproto_spread_mean", 0.0),
        "pseudo_accept_rate": mean_m.get("pseudo_accept_rate", 0.0),
        "bg_auroc": bg_m["auroc"],
        "bg_fpr95": bg_m["fpr95"],
        "wall_sec": time.time() - t0,
    }
    if x_ood is not None:
        ood_confs = []
        for i in range(0, len(x_ood), 256):
            rng, ek = jax.random.split(rng)
            _, cf_ood, _, _ = eval_proto_and_trimodal(
                cur_p, cur_bs, synced_protos_j, jnp.asarray(x_ood[i : i + 256]), ek
            )
            ood_confs.append(np.asarray(cf_ood))
        ood_m = auroc_and_fpr95(id_conf, np.concatenate(ood_confs, axis=0))
        out["ood_auroc"] = ood_m["auroc"]
        out["ood_fpr95"] = ood_m["fpr95"]
    return out


def parse_args(argv: list[str] | None = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description="Sinter-SSL Semi-SL & Abstention Benchmark")
    ap.add_argument("--config", default="cifar100")
    ap.add_argument("--arch", default="vit_tiny")
    ap.add_argument("--vit_patch_size", type=int, default=0)
    ap.add_argument("--emb_dims", type=int, default=0)
    ap.add_argument("--pooling", default="certainty")
    ap.add_argument(
        "--use_cls_token",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=None,
    )
    ap.add_argument(
        "--cls_mask_patch_queries",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=None,
    )
    ap.add_argument("--weights", default="")
    ap.add_argument(
        "--method",
        default="proto_trimodal",
        choices=["frozen_probe", "fixmatch", "proto_star", "proto_trimodal"],
    )
    ap.add_argument("--semisl_tap", default="encoder", choices=["encoder", "ssl_head"])
    ap.add_argument("--whitening", default="zca", choices=["zca", "none"])
    ap.add_argument("--num_subprototypes", type=int, default=4)
    ap.add_argument("--subproto_prior_strength", type=float, default=0.0)
    ap.add_argument("--subproto_temp", type=float, default=0.0)
    ap.add_argument("--subproto_shrinkage", type=float, default=0.35)
    ap.add_argument("--student_submode_scale", type=float, default=0.0)
    ap.add_argument("--proto_div_weight", type=float, default=0.01)
    ap.add_argument("--proto_div_sigma_sq", type=float, default=0.02)
    ap.add_argument("--proto_tether_weight", type=float, default=0.25)
    ap.add_argument("--proto_em_weight", type=float, default=0.15)
    ap.add_argument("--proto_barrier_weight", type=float, default=0.02)
    ap.add_argument("--star_loss_weight", type=float, default=0.15)
    ap.add_argument("--center_loss_weight", type=float, default=0.50)
    ap.add_argument("--label_fraction", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--views", type=int, default=3)
    ap.add_argument("--lr", type=float, default=8e-4)
    ap.add_argument("--backbone_lr_mult", type=float, default=0.0)
    ap.add_argument("--proto_lr_mult", type=float, default=0.0)
    ap.add_argument("--ce_mode", default="barron", choices=["barron", "standard"])
    ap.add_argument("--attn_softmax_mode", default="barron", choices=["barron", "standard"])
    ap.add_argument("--compute_dtype", default="bfloat16")
    ap.add_argument(
        "--mag_gate_mode",
        default="maxent_half",
        choices=["legacy", "maxent_half", "maxent", "none"],
    )
    ap.add_argument("--sup_ce_weight", type=float, default=1.0)
    ap.add_argument("--pseudo_ce_weight", type=float, default=1.0)
    ap.add_argument("--proto_dist_temp", type=float, default=0.0)
    ap.add_argument("--tau_z", type=float, default=0.15)
    ap.add_argument("--tau_rho", type=float, default=0.35)
    ap.add_argument("--r_capture", type=float, default=1.85)
    ap.add_argument("--tau_p", type=float, default=-1.0)
    ap.add_argument("--radial_gamma", type=float, default=2.0)
    ap.add_argument("--posterior_power", type=float, default=0.50)
    ap.add_argument("--pseudo_weight", type=float, default=1.0)
    ap.add_argument("--fixmatch_threshold", type=float, default=0.95)
    ap.add_argument("--fixmatch_wd", type=float, default=1e-4)
    ap.add_argument("--ood_dataset", default="uoft-cs/cifar10")
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--max_train_samples", type=int, default=0)
    ap.add_argument("--max_test_samples", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output_json", default="")
    ap.add_argument("--use_trackio", action="store_true", default=True)
    ap.add_argument("--no_trackio", action="store_false", dest="use_trackio")
    ap.add_argument("--project", default="sinter-ssl-semisl")
    ap.add_argument("--run_name", default="")
    ap.add_argument("--run_group", default="")
    parsed = ap.parse_args(raw_argv)
    parsed._explicit_attn_mode = any(
        a == "--attn_softmax_mode" or a.startswith("--attn_softmax_mode=")
        for a in raw_argv
    )
    return parsed


if __name__ == "__main__":
    run_semisl_experiment(parse_args())
