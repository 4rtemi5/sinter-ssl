# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Unified Zero-Leakage Multi-Dataset Evaluation Suite (ImageNet-1k, CIFAR-10/100, CUB-200-2011).

For each Sinter-SSL checkpoint, performs:
1. Affine-norm gauge & saliency concentration audit (``encoder_norm`` & ``cls_norm``).
2. Single-pass zero-remainder multi-block feature extraction (``center_crop=True``):
   - Dual-branch ``[CLS]`` ViT: ``b1_cert``, ``b1_cls``, ``b1_dual``, ``b1_cls_cert``,
     ``b1_cls_dual``, ``b4_cert``, ``b4_cls``, ``b4_dual``, ``b4_cls_cert``, ``b4_cls_dual``.
   - Patch-only ViT: ``b1_cert``, ``b1_dual``, ``b4_cert``, ``b4_dual``.
3. Strict zero-test-leakage (``train_val`` / ``train-LOO`` selected) evaluations:
   - ``100%`` Multi-LR + L2 Linear Probe (``val_selected``, ``fixed_lr01``, ``dino_grid_max``).
   - ``10%`` & ``1%`` Stratified L2-Regularized Linear Probes.
   - Raw Euclidean ``k``-NN, Z-Score ``k``-NN, and Power-ZCA + Temperature ``k``-NN (``k=1,10,20,30``).
   - True Parameter-Free Nearest Class Mean (``raw``, ``zscore``, ``simpleshot``, ``zca``) + Online Centroid.
4. Optional Zero-Shot CUB-200-2011 Foreground Localization (``enc_cmag``, ``cls_attn``, ``euc_tokencut``).
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import os
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.45")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from flax.jax_utils import replicate  # noqa: E402

from eval_dense_localization import evaluate_checkpoint, load_cub_test_rows  # noqa: E402
from linear_probe import (  # noqa: E402
    _explicit_flags,
    _str2bool,
    apply_sidecar_defaults,
    build_model,
    build_stratified_indices,
    extract_features,
    solve_multi_head_linear_probe,
)
from src.checkpointing import load_checkpoint  # noqa: E402
from src.dataset import get_np_dataset, load_dataset, trim_host_malloc  # noqa: E402
from src.loss import get_sq_dist  # noqa: E402
from src.metric_utils import (  # noqa: E402
    LazyAffineGallery as _LazyAffineGallery,
    apply_linear_whitening,
    calculate_knn_accuracies,
    evaluate_nearest_class_mean,
    fit_unsupervised_zca_family,
)
from src.online_eval import test_step_nblocks_with_probe  # noqa: E402
from src.tracking import finish_tracker, init_tracker, log_metrics  # noqa: E402


def _norm_gauge_stats(ln_dict: dict | None) -> dict | None:
    if not isinstance(ln_dict, dict) or "scale" not in ln_dict:
        return None
    g = np.asarray(ln_dict["scale"], dtype=np.float64).ravel()
    g2 = np.square(g)
    tot = max(float(np.sum(g2)), 1e-12)
    top1_frac = float(np.max(g2) / tot)
    top3_frac = float(np.sum(np.sort(g2)[-3:]) / tot)
    eff_rank = float((tot * tot) / max(float(np.sum(np.square(g2))), 1e-24))
    return {
        "l2_norm": float(np.sqrt(tot)),
        "max_abs": float(np.max(np.abs(g))),
        "min_abs": float(np.min(np.abs(g))),
        "top1_energy_frac": top1_frac,
        "top3_energy_frac": top3_frac,
        "participation_ratio": eff_rank,
    }


def _fixed_lr_top1(probe_res: dict, target_lr: float = 0.1) -> float | None:
    for row in probe_res.get("grid_results", []):
        if abs(float(row["lr"]) - target_lr) < 1e-8 and abs(float(row["wd"])) < 1e-12:
            return float(row["test_top1"])
    return None


def evaluate_knn_upside(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    *,
    num_classes: int,
    ks: tuple[int, ...] = (1, 10, 20, 30),
    chunk_size: int = 2048,
    seed: int = 42,
) -> dict:
    """Evaluate z-score, cosine-temperature, and unsupervised Power-ZCA k-NN (train-LOO selected)."""
    out: dict[str, dict] = {}

    def _fmt_map(m):
        return {str(k): float(v) for k, v in m.items()}

    n_tr, d = x_train.shape
    sx = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_tr, 65536):
        sx += np.sum(x_train[s : s + 65536].astype(np.float64), axis=0)
    mu_g = (sx / float(n_tr)).astype(np.float32)
    ssq = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_tr, 65536):
        ssq += np.sum(
            np.square(x_train[s : s + 65536].astype(np.float64) - mu_g[None, :]),
            axis=0,
        )
    inv_sd = (1.0 / (np.sqrt(ssq / float(n_tr)) + 1e-6)).astype(np.float32)

    g_z = _LazyAffineGallery(x_train, mu_g, inv_sd=inv_sd)
    q_z = ((np.asarray(x_test, dtype=np.float32) - mu_g[None, :]) * inv_sd[None, :]).astype(
        np.float32
    )

    out["zscore_uniform"] = _fmt_map(
        calculate_knn_accuracies(
            q_z, g_z, y_test, y_train, num_classes=num_classes, ks=ks, chunk_size=chunk_size
        )
    )
    out["zscore_cosine_temp007"] = _fmt_map(
        calculate_knn_accuracies(
            q_z,
            g_z,
            y_test,
            y_train,
            num_classes=num_classes,
            ks=ks,
            chunk_size=chunk_size,
            metric="cosine",
            weighting="temperature",
            temperature=0.07,
        )
    )
    del q_z, g_z
    trim_host_malloc()

    rng = np.random.default_rng(seed + 314)
    loo_n = min(10000, n_tr)
    loo_idx = rng.choice(n_tr, size=loo_n, replace=False)

    mu_z, w_z_map = fit_unsupervised_zca_family(
        x_train, reg=0.05, powers=(0.50, 0.75, 1.00)
    )
    best_loo = -1.0
    best_params = (0.75, "euclidean", "temperature", 0.15)
    k_loo = min(20, max(1, loo_n - 1))
    for p_cand in (0.50, 0.75, 1.00):
        w_z = w_z_map[p_cand]
        x_loo = apply_linear_whitening(x_train[loo_idx], mu_z, w_z)
        y_loo = y_train[loo_idx]
        for metric_c, w_mode, t_list in (
            ("euclidean", "uniform", (0.1,)),
            ("euclidean", "temperature", (0.08, 0.15, 0.25)),
            ("euclidean", "student_t", (0.10, 0.25)),
            ("cosine", "temperature", (0.05, 0.07, 0.10)),
        ):
            for t_c in t_list:
                acc_loo = float(
                    calculate_knn_accuracies(
                        x_loo,
                        x_loo,
                        y_loo,
                        None,
                        num_classes=num_classes,
                        ks=(k_loo,),
                        chunk_size=512,
                        metric=metric_c,
                        weighting=w_mode,
                        temperature=t_c,
                    )[k_loo]
                )
                if acc_loo > best_loo:
                    best_loo = acc_loo
                    best_params = (p_cand, metric_c, w_mode, t_c)
        del x_loo

    p_star, m_star, w_star, t_star = best_params
    w_best = w_z_map[p_star]
    g_zca = _LazyAffineGallery(x_train, mu_z, proj=w_best)
    q_zca = apply_linear_whitening(x_test, mu_z, w_best)
    del mu_z, w_z_map, w_best

    out["zca_uniform"] = _fmt_map(
        calculate_knn_accuracies(
            q_zca,
            g_zca,
            y_test,
            y_train,
            num_classes=num_classes,
            ks=ks,
            chunk_size=chunk_size,
            metric="euclidean",
            weighting="uniform",
        )
    )
    out["zca_cosine_temp007"] = _fmt_map(
        calculate_knn_accuracies(
            q_zca,
            g_zca,
            y_test,
            y_train,
            num_classes=num_classes,
            ks=ks,
            chunk_size=chunk_size,
            metric="cosine",
            weighting="temperature",
            temperature=0.07,
        )
    )
    out["zca_euc_temp"] = _fmt_map(
        calculate_knn_accuracies(
            q_zca,
            g_zca,
            y_test,
            y_train,
            num_classes=num_classes,
            ks=ks,
            chunk_size=chunk_size,
            metric="euclidean",
            weighting="temperature",
            temperature=0.15,
        )
    )
    if m_star == "euclidean" and w_star == "uniform":
        out["zca_val_selected"] = dict(out["zca_uniform"])
    elif m_star == "cosine" and w_star == "temperature" and abs(t_star - 0.07) < 1e-12:
        out["zca_val_selected"] = dict(out["zca_cosine_temp007"])
    elif m_star == "euclidean" and w_star == "temperature" and abs(t_star - 0.15) < 1e-12:
        out["zca_val_selected"] = dict(out["zca_euc_temp"])
    else:
        out["zca_val_selected"] = _fmt_map(
            calculate_knn_accuracies(
                q_zca,
                g_zca,
                y_test,
                y_train,
                num_classes=num_classes,
                ks=ks,
                chunk_size=chunk_size,
                metric=m_star,
                weighting=w_star,
                temperature=t_star,
            )
        )
    out["selected_knn_config"] = {
        "zca_power": p_star,
        "metric": m_star,
        "weighting": w_star,
        "temperature": t_star,
        "train_loo_20nn": best_loo,
    }
    del g_zca, q_zca
    trim_host_malloc()
    return out


def readout_names_for_model(*, has_cls: bool) -> tuple[str, ...]:
    """Return available named readout keys for the given ViT configuration."""
    if has_cls:
        return (
            "b1_cert",
            "b1_cls",
            "b1_dual",
            "b1_cls_cert",
            "b1_cls_dual",
            "b4_cert",
            "b4_cls",
            "b4_dual",
            "b4_cls_cert",
            "b4_cls_dual",
        )
    return ("b1_cert", "b1_dual", "b4_cert", "b4_dual")


def extract_single_readout(
    x_all: np.ndarray, rname: str, *, has_cls: bool
) -> np.ndarray:
    """Slice or concatenate a single readout lazily without materializing unused views."""
    total_dim = int(x_all.shape[1])
    if has_cls:
        if total_dim % 12 != 0:
            raise ValueError(f"Expected 12*D cls_dual dim, got {total_dim}")
        d_blk = total_dim // 12
        cls_b4 = slice(0, 4 * d_blk)
        cert_b4 = slice(4 * d_blk, 8 * d_blk)
        cls_b1 = slice(3 * d_blk, 4 * d_blk)
        cert_b1 = slice(7 * d_blk, 8 * d_blk)
        mean_b1 = slice(11 * d_blk, 12 * d_blk)
        if rname == "b1_cert":
            return x_all[:, cert_b1]
        if rname == "b1_cls":
            return x_all[:, cls_b1]
        if rname == "b1_dual":
            return np.concatenate([x_all[:, cert_b1], x_all[:, mean_b1]], axis=-1)
        if rname == "b1_cls_cert":
            return np.concatenate([x_all[:, cls_b1], x_all[:, cert_b1]], axis=-1)
        if rname == "b1_cls_dual":
            return np.concatenate(
                [x_all[:, cls_b1], x_all[:, cert_b1], x_all[:, mean_b1]], axis=-1
            )
        if rname == "b4_cert":
            return x_all[:, cert_b4]
        if rname == "b4_cls":
            return x_all[:, cls_b4]
        if rname == "b4_dual":
            return x_all[:, 4 * d_blk : 12 * d_blk]
        if rname == "b4_cls_cert":
            return x_all[:, 0 : 8 * d_blk]
        if rname == "b4_cls_dual":
            return x_all
        raise KeyError(rname)

    if total_dim % 8 != 0:
        raise ValueError(f"Expected 8*D dual dim, got {total_dim}")
    d_blk = total_dim // 8
    cert_b4 = slice(0, 4 * d_blk)
    cert_b1 = slice(3 * d_blk, 4 * d_blk)
    mean_b1 = slice(7 * d_blk, 8 * d_blk)
    if rname == "b1_cert":
        return x_all[:, cert_b1]
    if rname == "b1_dual":
        return np.concatenate([x_all[:, cert_b1], x_all[:, mean_b1]], axis=-1)
    if rname == "b4_cert":
        return x_all[:, cert_b4]
    if rname == "b4_dual":
        return x_all
    raise KeyError(rname)


def _compute_online_centroid_full_test(
    args,
    model,
    params,
    batch_stats,
    num_classes: int,
    *,
    max_batches: int = 0,
) -> float | None:
    n_dev = jax.local_device_count()
    target_bs = max(n_dev, (int(args.batch_size) // n_dev) * n_dev)
    test_ds = load_dataset(
        split="test",
        dataset=args.dataset,
        img_size=args.img_size,
        base_size=args.base_size,
        batch_size=target_bs,
        augs=None,
        drop_remainder=False,
        use_bbox_crop=bool(getattr(args, "use_bbox_crop", False)),
    )
    lin_list, lbl_list = [], []
    host_cent = None
    for step_i, b in enumerate(get_np_dataset(test_ds)):
        if max_batches > 0 and step_i >= max_batches:
            break
        raw_im = np.asarray(b["images"])
        raw_lb = np.asarray(b["label"]).reshape(-1)
        real_n = int(raw_im.shape[0])
        if real_n <= 0:
            continue
        if real_n < target_bs:
            pad_n = target_bs - real_n
            raw_im = np.concatenate(
                [raw_im, np.broadcast_to(raw_im[-1:], (pad_n, *raw_im.shape[1:]))],
                axis=0,
            )
        pd = target_bs // n_dev
        im_pm = raw_im.reshape(n_dev, pd, *raw_im.shape[1:])
        _emb, emb_lin, _lg, cents = test_step_nblocks_with_probe(
            params, batch_stats, im_pm, model.apply, 4
        )
        lin_list.append(
            np.asarray(jax.device_get(emb_lin)).reshape(-1, emb_lin.shape[-1])[:real_n]
        )
        lbl_list.append(raw_lb)
        if host_cent is None and cents is not None:
            host_cent = np.asarray(jax.device_get(cents[0]))
    if (
        host_cent is not None
        and lin_list
        and host_cent.shape[0] == num_classes
        and lin_list[0].shape[-1] == host_cent.shape[-1]
    ):
        lin_all = np.concatenate(lin_list, axis=0)
        lbl_all = np.concatenate(lbl_list, axis=0)
        d2 = np.asarray(get_sq_dist(jnp.asarray(lin_all), jnp.asarray(host_cent)))
        return float(np.mean(np.argmin(d2, axis=-1) == lbl_all))
    return None


def evaluate_single_checkpoint(
    label: str,
    weights_path: str,
    *,
    config_name: str,
    explicit_flags: set[str],
    use_bbox_crop_override: bool | None = None,
    img_size_override: int | None = None,
    base_size_override: int | None = None,
    probe_epochs: int = 80,
    batch_size: int = 500,
    probe_solve_batch_size: int = 512,
    readout_filter: set[str] | None = None,
    eval_localization: bool = True,
    cub_rows_cache: dict[int, list] | None = None,
    cub_max_samples: int = 1000,
    seed: int = 42,
    max_batches: int = 0,
) -> dict:
    t0 = time.time()
    cfg_mod = importlib.import_module(f"configs.{config_name}")
    base = cfg_mod.get_config()

    variables, meta = load_checkpoint(weights_path, weights_only=True)
    raw_params = variables["params"]
    has_cls = "cls_token" in raw_params or bool((meta or {}).get("use_cls_token", True))

    class _Args:
        pass

    args = _Args()
    args.arch = base.arch
    args.vit_patch_size = base.vit_patch_size or 4
    args.emb_dims = base.emb_dims
    args.mlp_head_hidden_dim = 0
    args.num_classes = base.num_classes
    args.use_cls_token = has_cls
    args.cls_mask_patch_queries = bool(
        has_cls and (meta or {}).get("cls_mask_patch_queries", True)
    )
    args.pooling = str(getattr(base, "pooling", "certainty") or "certainty")
    args.pos_embed_interpolate = True
    args.attn_softmax_mode = "barron"
    args.compute_dtype = "bfloat16"
    args.img_size = img_size_override or base.img_size
    args.base_size = base_size_override or base.base_size
    args.use_bbox_crop = (
        base.use_bbox_crop if use_bbox_crop_override is None else bool(use_bbox_crop_override)
    )
    args.batch_size = batch_size
    args.center_crop = True
    args.seed = seed
    args.max_batches = max_batches

    eff_explicit = set(explicit_flags)
    is_cross_dataset = (
        meta is not None
        and meta.get("dataset") is not None
        and base.dataset is not None
        and meta.get("dataset") != base.dataset
    )
    if is_cross_dataset:
        eff_explicit |= {"num_classes", "img_size", "base_size", "use_bbox_crop"}
    if use_bbox_crop_override is not None:
        eff_explicit.add("use_bbox_crop")
    if img_size_override is not None:
        eff_explicit.add("img_size")
    if base_size_override is not None:
        eff_explicit.add("base_size")

    apply_sidecar_defaults(args, meta, eff_explicit)
    if (
        (not meta or meta.get("arch") is None)
        and "arch" not in eff_explicit
        and isinstance(raw_params, dict)
        and isinstance(raw_params.get("embedding"), dict)
        and "kernel" in raw_params["embedding"]
    ):
        emb_k = raw_params["embedding"]["kernel"]
        h_dim = int(emb_k.shape[-1])
        args.arch = {
            192: "vit_tiny",
            384: "vit_small",
            768: "vit_base",
            1024: "vit_large",
        }.get(h_dim, args.arch)
        if "vit_patch_size" not in eff_explicit:
            args.vit_patch_size = int(emb_k.shape[0])
    args.dataset = base.dataset
    args.img_size = args.img_size or base.img_size
    args.base_size = args.base_size or base.base_size
    num_classes = int(args.num_classes or base.num_classes)
    all_names = readout_names_for_model(has_cls=has_cls)
    active_names = [
        n for n in all_names if (readout_filter is None or n in readout_filter)
    ]
    if not active_names:
        raise ValueError(
            f"[{label}] Requested --readouts={sorted(readout_filter or ())} "
            f"matched none of available readouts {list(all_names)}."
        )

    tr_params = raw_params.get("Transformer", {})
    cls_mask_pq = bool(has_cls and getattr(args, "cls_mask_patch_queries", True))
    gauge_info = {
        "has_cls_token": has_cls,
        "cls_mask_patch_queries": cls_mask_pq,
        "encoder_norm": _norm_gauge_stats(tr_params.get("encoder_norm")),
        "cls_norm": _norm_gauge_stats(tr_params.get("cls_norm")),
    }

    if not hasattr(args, "_train_pooling") or getattr(args, "_train_pooling", None) is None:
        args._train_pooling = str(args.pooling)
    args.n_last_blocks = 4
    args.pooling = "cls_dual" if has_cls else "dual"

    params = replicate(raw_params)
    batch_stats = replicate(variables.get("batch_stats", {}))
    model = build_model(args, num_classes, params=raw_params)
    del variables, raw_params

    print(
        f"\n[{label}] dataset={args.dataset} (bbox={args.use_bbox_crop}, cross_ds={is_cross_dataset}) "
        f"arch={args.arch} pooling={args.pooling} ...",
        flush=True,
    )
    x_tr_j, y_tr = extract_features(args, model, params, batch_stats, "train", num_classes)
    x_te_j, y_te = extract_features(args, model, params, batch_stats, "test", num_classes)

    online_centroid_acc = (
        None
        if is_cross_dataset
        else _compute_online_centroid_full_test(
            args,
            model,
            params,
            batch_stats,
            num_classes,
            max_batches=max_batches,
        )
    )

    del params, batch_stats, model
    jax.clear_caches()
    x_tr_all = np.asarray(x_tr_j, dtype=np.float32)
    x_te_all = np.asarray(x_te_j, dtype=np.float32)
    y_tr_np = np.asarray(y_tr, dtype=np.int32)
    y_te_np = np.asarray(y_te, dtype=np.int32)
    del x_tr_j, x_te_j
    gc.collect()
    trim_host_malloc()

    n_train = int(len(y_tr_np))
    n_test = int(len(y_te_np))
    lrs_100 = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]
    wds_100 = (
        [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 1e-1]
        if n_train <= 60000
        else [0.0, 1e-4, 1e-3, 1e-2]
    )

    idx_10 = build_stratified_indices(y_tr_np, 0.10, seed)
    idx_01 = build_stratified_indices(y_tr_np, 0.01, seed)
    lrs_low = [0.05, 0.02, 0.1, 0.2]
    wds_low = [1e-2, 1e-3, 1e-1, 1e-4, 0.0]
    ks_eval = tuple(k for k in (1, 10, 20, 30) if k < n_train) or (1,)

    eff_p100_bs = min(probe_solve_batch_size, max(64, n_train // 20))
    readouts_out: dict[str, dict] = {}

    for r_idx, rname in enumerate(active_names):
        x_tr_r = extract_single_readout(x_tr_all, rname, has_cls=has_cls)
        x_te_r = np.ascontiguousarray(
            extract_single_readout(x_te_all, rname, has_cls=has_cls),
            dtype=np.float32,
        )
        if r_idx + 1 == len(active_names) and (
            x_tr_r is x_tr_all
            or (x_tr_r.base is not x_tr_all and x_tr_r.base is not getattr(x_tr_all, "base", None))
        ):
            x_tr_all = None
            x_te_all = None
            gc.collect()
            trim_host_malloc()

        test_norm = float(np.mean(np.linalg.norm(x_te_r, axis=-1)))

        p100 = solve_multi_head_linear_probe(
            x_tr_r,
            y_tr_np,
            x_te_r,
            y_te_np,
            num_classes=num_classes,
            lrs=lrs_100,
            wds=wds_100,
            epochs=probe_epochs,
            batch_size=eff_p100_bs,
            ce_mode="barron",
            seed=seed,
            val_split_fraction=0.10,
            verbose=False,
        )
        p100["fixed_lr01_top1"] = _fixed_lr_top1(p100, 0.1)

        p10 = solve_multi_head_linear_probe(
            x_tr_r[idx_10],
            y_tr_np[idx_10],
            x_te_r,
            y_te_np,
            num_classes=num_classes,
            lrs=lrs_low,
            wds=wds_low,
            epochs=probe_epochs,
            batch_size=min(probe_solve_batch_size, max(32, len(idx_10) // 10)),
            ce_mode="barron",
            seed=seed,
            val_split_fraction=0.15,
            verbose=False,
        )
        p01 = solve_multi_head_linear_probe(
            x_tr_r[idx_01],
            y_tr_np[idx_01],
            x_te_r,
            y_te_np,
            num_classes=num_classes,
            lrs=lrs_low,
            wds=wds_low,
            epochs=probe_epochs,
            batch_size=min(probe_solve_batch_size, max(32, len(idx_01) // 4)),
            ce_mode="barron",
            seed=seed,
            val_split_fraction=0.20,
            verbose=False,
        )

        raw_knn_map = calculate_knn_accuracies(
            x_te_r,
            x_tr_r,
            y_te_np,
            y_tr_np,
            num_classes=num_classes,
            ks=ks_eval,
            chunk_size=2048,
            metric="euclidean",
            weighting="uniform",
        )
        raw_knn = {str(k): float(v) for k, v in raw_knn_map.items()}
        knn_up = evaluate_knn_upside(
            x_tr_r,
            y_tr_np,
            x_te_r,
            y_te_np,
            num_classes=num_classes,
            ks=ks_eval,
            chunk_size=2048,
            seed=seed,
        )
        knn_up["raw_euclidean"] = raw_knn

        ncm_100 = {
            m_n: evaluate_nearest_class_mean(
                x_tr_r,
                y_tr_np,
                x_te_r,
                y_te_np,
                num_classes=num_classes,
                mode=m_n,
                zca_reg=0.05,
                zca_power=0.75,
            )
            for m_n in ("raw", "zscore", "simpleshot", "zca")
        }

        k_disp = "20" if "20" in raw_knn else str(ks_eval[-1])
        readouts_out[rname] = {
            "dim": int(x_tr_r.shape[1]),
            "test_l2_norm": test_norm,
            "probe_100pct": {
                "train_val_top1": p100["train_val_top1"],
                "val_selected_top1": p100["test_top1"],
                "val_selected_top5": p100["test_top5"],
                "selected_lr": p100["selected_lr"],
                "selected_wd": p100["selected_wd"],
                "fixed_lr01_top1": p100["fixed_lr01_top1"],
                "dino_grid_max_top1": p100["dino_grid_max_top1"],
            },
            "probe_10pct": {
                "train_val_top1": p10["train_val_top1"],
                "val_selected_top1": p10["test_top1"],
                "val_selected_top5": p10["test_top5"],
                "selected_lr": p10["selected_lr"],
                "selected_wd": p10["selected_wd"],
            },
            "probe_1pct": {
                "train_val_top1": p01["train_val_top1"],
                "val_selected_top1": p01["test_top1"],
                "val_selected_top5": p01["test_top5"],
                "selected_lr": p01["selected_lr"],
                "selected_wd": p01["selected_wd"],
            },
            "knn": knn_up,
            "ncm_100pct": ncm_100,
        }
        print(
            f"  [{label} | {rname:11s} ({x_tr_r.shape[1]:4d}d)] "
            f"100%={p100['test_top1']*100:5.2f}% (val={p100['train_val_top1']*100:5.2f}%, grid={p100['dino_grid_max_top1']*100:5.2f}%) | "
            f"10%={p10['test_top1']*100:5.2f}% | "
            f"1%={p01['test_top1']*100:5.2f}% | "
            f"kNN{k_disp}(raw/ZCA)={raw_knn[k_disp]*100:5.2f}%/{knn_up['zca_val_selected'][k_disp]*100:5.2f}% | "
            f"NCM(raw/ZCA)={ncm_100['raw']['top1']*100:5.2f}%/{ncm_100['zca']['top1']*100:5.2f}%",
            flush=True,
        )
        del x_tr_r, x_te_r
        if r_idx + 1 == len(active_names):
            x_tr_all = None
            x_te_all = None
            gc.collect()
            trim_host_malloc()
        jax.clear_caches()

    x_tr_all = None
    x_te_all = None
    gc.collect()
    trim_host_malloc()

    loc_maps = None
    if eval_localization:
        loc_img_sz = int(args.img_size)
        cache_dict = cub_rows_cache if cub_rows_cache is not None else {}
        if loc_img_sz not in cache_dict:
            cache_dict[loc_img_sz] = load_cub_test_rows(
                img_size=loc_img_sz, max_samples=cub_max_samples
            )
        cub_rows = cache_dict[loc_img_sz]
        if cub_rows:
            loc_res = evaluate_checkpoint(
                weights_path,
                cub_rows,
                arch=args.arch,
                patch_size=int(args.vit_patch_size),
                img_size=int(args.img_size),
                batch_size=256 if int(args.img_size) <= 64 else 128,
                attn_softmax_mode="barron",
                explicit_attn_mode=False,
                pos_embed_interpolate=bool(args.pos_embed_interpolate),
                cls_mask_patch_queries=cls_mask_pq,
            )
            loc_maps = loc_res["maps"]
            enc_cm = loc_maps["enc_cmag"]
            euc_tc = loc_maps.get("euc_tokencut", {})
            tc_box_miou = euc_tc.get("best_box_iou", 0.0)
            print(
                f"  [{label} | CUB-200 Loc @ {args.img_size}px] "
                f"enc_cmag AUROC={enc_cm['pixel_auroc']*100:5.2f}% (CorLoc={enc_cm['corloc_50']*100:5.2f}%) | "
                f"Euc-TokenCut CorLoc={euc_tc.get('corloc_50', 0.0)*100:5.2f}% "
                f"(Box mIoU={tc_box_miou*100:5.2f}%)",
                flush=True,
            )

    best_probe_r = max(
        readouts_out.items(),
        key=lambda kv: (
            kv[1]["probe_100pct"]["train_val_top1"],
            kv[1]["knn"]["selected_knn_config"]["train_loo_20nn"],
        ),
    )
    return {
        "label": label,
        "weights": weights_path,
        "config": config_name,
        "dataset": args.dataset,
        "use_bbox_crop": bool(args.use_bbox_crop),
        "arch": args.arch,
        "has_cls_token": has_cls,
        "cls_mask_patch_queries": cls_mask_pq,
        "n_train": n_train,
        "n_test": n_test,
        "online_learned_centroid_top1": online_centroid_acc,
        "best_readout": best_probe_r[0],
        "best_train_val_top1": best_probe_r[1]["probe_100pct"]["train_val_top1"],
        "best_val_selected_top1": best_probe_r[1]["probe_100pct"]["val_selected_top1"],
        "norm_gauge": gauge_info,
        "readouts": readouts_out,
        "localization_cub200": loc_maps,
        "wall_sec": time.time() - t0,
    }


def _render_markdown(results: dict[str, dict], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        "| Run | Dataset | Arch | `N_tr / N_te` | Online Centroid | Best Readout | `100%` Probe *(Val-Sel / Grid)* | `10%` L2 | `1%` L2 | `20-NN` *(Raw / ZCA+T)* | `100%` NCM *(Raw / ZCA)* | CUB-200 `enc_cmag` AUROC *(Euc-TC CorLoc)* |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for lbl, arm in results.items():
        rname = arm["best_readout"]
        r = arm["readouts"][rname]
        oc = (
            f"`{arm['online_learned_centroid_top1']*100:.2f}%`"
            if arm["online_learned_centroid_top1"] is not None
            else "—"
        )
        p100_v = r["probe_100pct"]["val_selected_top1"] * 100.0
        p100_g = r["probe_100pct"]["dino_grid_max_top1"] * 100.0
        p10 = r["probe_10pct"]["val_selected_top1"] * 100.0
        p01 = r["probe_1pct"]["val_selected_top1"] * 100.0
        raw_knn = r["knn"]["raw_euclidean"]
        zca_knn = r["knn"]["zca_val_selected"]
        k_key = "20" if "20" in raw_knn else sorted(raw_knn.keys(), key=int)[-1]
        k_str = f"`{raw_knn[k_key]*100:.2f}% / {zca_knn[k_key]*100:.2f}%`"
        ncm = r["ncm_100pct"]
        n_str = f"`{ncm['raw']['top1']*100:.2f}% / {ncm['zca']['top1']*100:.2f}%`"
        loc = arm.get("localization_cub200")
        if loc and "enc_cmag" in loc:
            auroc = loc["enc_cmag"]["pixel_auroc"] * 100.0
            tc = loc.get("euc_tokencut", {}).get("corloc_50", loc["enc_cmag"]["corloc_50"]) * 100.0
            loc_str = f"`{auroc:.2f}%` *(`{tc:.2f}%`)*"
        else:
            loc_str = "—"
        ds_short = str(arm["dataset"]).split("/")[-1]
        if "birds" in ds_short:
            ds_short = "cub200" + ("(bbox)" if arm["use_bbox_crop"] else "(full)")
        lines.append(
            f"| `{lbl}` | `{ds_short}` | `{arm['arch']}` | `{arm['n_train']}/{arm['n_test']}` | "
            f"{oc} | `{rname}` ({r['dim']}d) | **`{p100_v:.2f}%`** *(`{p100_g:.2f}%`)* | "
            f"`{p10:.2f}%` | `{p01:.2f}%` | {k_str} | {n_str} | {loc_str} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    explicit = _explicit_flags(sys.argv[1:])
    ap = argparse.ArgumentParser(description="Unified Sinter-SSL Benchmark Suite")
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--config", type=str, required=True)
    ap.add_argument("--use_bbox_crop", type=_str2bool, default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--base_size", type=int, default=None)
    ap.add_argument("--probe_epochs", type=int, default=80)
    ap.add_argument("--batch_size", type=int, default=500)
    ap.add_argument("--probe_solve_batch_size", type=int, default=512)
    ap.add_argument("--readouts", type=str, default="")
    ap.add_argument("--eval_localization", type=_str2bool, default=True)
    ap.add_argument("--cub_max_samples", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--resume_json", type=_str2bool, default=True)
    ap.add_argument("--use_trackio", type=_str2bool, default=True)
    ap.add_argument("--trackio_project", type=str, default="sinter-ssl-eval")
    ap.add_argument("--run_name", type=str, default="sinter-benchmark-eval")
    ap.add_argument("--title", type=str, default="Sinter-SSL Benchmark Summary")
    ap.add_argument("--output_json", type=str, required=True)
    ap.add_argument("--output_md", type=str, default=None)
    args = ap.parse_args()

    if len(args.weights) != len(args.labels):
        raise ValueError("--weights and --labels must have the same length.")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    results: dict[str, dict] = {}
    if args.resume_json and os.path.exists(args.output_json):
        with open(args.output_json, "r", encoding="utf-8") as f:
            results = json.load(f)

    cub_rows_cache: dict[int, list] = {}
    readout_filter = (
        {tok.strip() for tok in args.readouts.split(",") if tok.strip()}
        if args.readouts.strip()
        else None
    )

    if args.use_trackio:
        init_tracker(
            vars(args),
            project=args.trackio_project,
            name=args.run_name,
            default_name="sinter-benchmark-eval",
        )

    try:
        for idx, (w_path, lbl) in enumerate(zip(args.weights, args.labels)):
            if lbl in results:
                print(f"[{lbl}] Cached in {args.output_json}; skipping.")
                continue
            res = evaluate_single_checkpoint(
                lbl,
                w_path,
                config_name=args.config,
                explicit_flags=explicit,
                use_bbox_crop_override=args.use_bbox_crop,
                img_size_override=args.img_size,
                base_size_override=args.base_size,
                probe_epochs=args.probe_epochs,
                batch_size=args.batch_size,
                probe_solve_batch_size=args.probe_solve_batch_size,
                readout_filter=readout_filter,
                eval_localization=args.eval_localization,
                cub_rows_cache=cub_rows_cache,
                cub_max_samples=args.cub_max_samples,
                seed=args.seed,
                max_batches=args.max_batches,
            )
            results[lbl] = res
            with open(args.output_json + ".tmp", "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, sort_keys=True)
            os.replace(args.output_json + ".tmp", args.output_json)
            if args.use_trackio:
                log_metrics(
                    {
                        f"sota/{lbl}/best_probe_100": res["best_val_selected_top1"],
                        f"sota/{lbl}/online_centroid": res["online_learned_centroid_top1"] or 0.0,
                    },
                    step=idx + 1,
                )

        if args.output_md:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_md)), exist_ok=True)
            md_txt = _render_markdown(results, args.title)
            with open(args.output_md, "w", encoding="utf-8") as mf:
                mf.write(md_txt + "\n")
            print(f"\nWrote markdown summary to {args.output_md}")
    finally:
        if args.use_trackio:
            finish_tracker()


if __name__ == "__main__":
    main()
