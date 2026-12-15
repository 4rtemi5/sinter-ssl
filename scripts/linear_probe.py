# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Offline linear probe on frozen Sinter-SSL features (supports Barron CE, label fractions & multi-head grids).

Loads a checkpoint (live, EMA, or soup, auto-discovering ``<weights>.meta.json`` sidecar
metadata when present), extracts center-cropped pooled backbone representations for train
and test sets, standardizes them on train stats, and fits multinomial logistic regression
with SGD + Nesterov momentum + cosine decay (optionally sweeping ``(lr, wd)`` in parallel
with zero test-set leakage via a stratified train-holdout split).
"""

from __future__ import annotations

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import argparse  # noqa: E402
import gc as _gc  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
from functools import partial  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax.jax_utils import replicate  # noqa: E402
from tqdm import tqdm  # noqa: E402

from src.augmentations import batched_augment  # noqa: E402
from src.barron_softmax import barron_cross_entropy  # noqa: E402
from src.base_config import AugmentationConfig  # noqa: E402
from src.checkpointing import MODEL_CLASSES as model_classes, load_checkpoint  # noqa: E402
from src.dataset import get_np_dataset, load_dataset  # noqa: E402
from src.online_eval import test_step, test_step_nblocks  # noqa: E402
from src.tracking import (  # noqa: E402
    checkpoint_run_tag,
    finish_tracker,
    init_tracker,
    log_metrics,
)

PROBE_AUGS = AugmentationConfig(
    affine=0.0,
    brightness=(0.0, 0.0),
    contrast=(1.0, 1.0),
    saturation=(1.0, 1.0),
    hue=(0.0, 0.0),
    grayscale=0.0,
    flip=0.5,
    crop=1.0,
    crop_area=(0.08, 1.0),
    log_uniform_aspect=True,
    crop_first=True,
    blur=0.0,
)


@partial(jax.pmap, static_broadcasted_argnums=[2, 3, 4, 5])
def _pmap_probe_augment(images, key, augs, n_views, img_size, out_dtype, valid_hw=None):
    return batched_augment(
        images, key, augs, n_views, img_size, 0, out_dtype, valid_hw=valid_hw
    )


@partial(jax.pmap, static_broadcasted_argnums=[3])
def _pmap_embed(params, batch_stats, images, model_apply_fn):
    embs, _lin, _logits, _c = model_apply_fn(
        {"params": params, "batch_stats": batch_stats}, images, train=False
    )
    return embs


@partial(jax.pmap, static_broadcasted_argnums=[3, 4])
def _pmap_embed_nblocks(params, batch_stats, images, model_apply_fn, n_last_blocks):
    return model_apply_fn(
        {"params": params, "batch_stats": batch_stats},
        images,
        n_last_blocks=n_last_blocks,
        train=False,
        method="extract_n_last_blocks",
    )


def _str2bool(v):
    return v.lower() in ("true", "1", "yes")


def _explicit_flags(argv: list[str]) -> set[str]:
    out = set()
    for tok in argv:
        if tok.startswith("--"):
            out.add(tok[2:].split("=", 1)[0])
    return out


def build_stratified_indices(
    labels: np.ndarray, label_fraction: float, seed: int
) -> np.ndarray:
    """Select an exact stratified class-balanced subset of indices."""
    if label_fraction >= 1.0:
        return np.arange(len(labels), dtype=np.int64)
    if label_fraction <= 0.0:
        raise ValueError(f"label_fraction must be > 0, got {label_fraction}")
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    chosen = []
    for c in classes:
        c_idx = np.flatnonzero(labels == c)
        k = max(1, int(round(len(c_idx) * label_fraction)))
        chosen.append(rng.choice(c_idx, size=min(k, len(c_idx)), replace=False))
    subset = np.concatenate(chosen, axis=0)
    rng.shuffle(subset)
    return subset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--arch", type=str, default="vit_small")
    p.add_argument("--vit_patch_size", type=int, default=16)
    p.add_argument("--emb_dims", type=int, default=512)
    p.add_argument("--mlp_head_hidden_dim", type=int, default=0)
    p.add_argument("--n_last_blocks", type=int, default=1)
    p.add_argument("--num_classes", type=int, default=None)
    p.add_argument("--use_cls_token", type=_str2bool, default=True)
    p.add_argument("--cls_mask_patch_queries", type=_str2bool, default=True)
    p.add_argument("--pooling", type=str, default="certainty")
    p.add_argument("--pos_embed_interpolate", type=_str2bool, default=True)
    p.add_argument("--attn_softmax_mode", type=str, default="barron")
    p.add_argument("--compute_dtype", type=str, default="float32")
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--base_size", type=int, default=None)
    p.add_argument("--use_bbox_crop", type=_str2bool, default=False)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--probe_solve_batch_size", type=int, default=None)
    p.add_argument("--probe_epochs", type=int, default=90)
    p.add_argument("--probe_lr", type=float, default=0.1)
    p.add_argument("--probe_wd", type=float, default=0.0)
    p.add_argument("--probe_lrs", type=str, default=None)
    p.add_argument("--probe_wds", type=str, default=None)
    p.add_argument("--val_split_fraction", type=float, default=0.10)
    p.add_argument("--probe_aug_views", type=int, default=1)
    p.add_argument("--center_crop", type=_str2bool, default=True)
    p.add_argument(
        "--ce_mode",
        type=str,
        default="barron",
        choices=("barron", "standard"),
    )
    p.add_argument("--label_fraction", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_trackio", type=_str2bool, default=False)
    p.add_argument("--trackio_project", type=str, default="sinter-ssl-probe")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--cache_features", type=str, default=None)
    p.add_argument("--max_batches", type=int, default=0)
    return p.parse_args()


def apply_sidecar_defaults(args, meta: dict | None, explicit: set[str]):
    if not meta:
        return
    mapping = (
        "arch",
        "vit_patch_size",
        "emb_dims",
        "mlp_head_hidden_dim",
        "num_classes",
        "use_cls_token",
        "cls_mask_patch_queries",
        "pooling",
        "pos_embed_interpolate",
        "attn_softmax_mode",
        "img_size",
        "base_size",
        "use_bbox_crop",
    )
    for key in mapping:
        if key in meta and meta[key] is not None and key not in explicit:
            setattr(args, key, meta[key])
    if "pooling" in meta and meta["pooling"] is not None:
        args._train_pooling = str(meta["pooling"])
    if (
        getattr(args, "pos_embed_interpolate", True)
        and "img_size" in meta
        and meta["img_size"] is not None
    ):
        args._train_img_size = int(meta["img_size"])


def build_model(args, num_classes, params=None):
    dtype = getattr(args, "compute_dtype", "float32")
    backbone_num_classes = num_classes
    backbone_out_dims = args.emb_dims
    if isinstance(params, dict):
        if isinstance(params.get("head_linear"), dict) and "kernel" in params["head_linear"]:
            backbone_num_classes = int(params["head_linear"]["kernel"].shape[-1])
        if isinstance(params.get("mlp_head_out"), dict) and "kernel" in params["mlp_head_out"]:
            backbone_out_dims = int(params["mlp_head_out"]["kernel"].shape[-1])
    has_cls = bool(getattr(args, "use_cls_token", True)) or (
        params is not None and "cls_token" in params
    )
    cls_mask_pq = bool(has_cls and getattr(args, "cls_mask_patch_queries", True))
    has_cls_head = params is not None and (
        "cls_mlp_head_1" in params or "cls_head_linear" in params
    )
    has_roi = isinstance(params, dict) and "roi_pred_proj" in params
    mlp_hidden = int(getattr(args, "mlp_head_hidden_dim", 0) or 0)
    if (
        isinstance(params, dict)
        and isinstance(params.get("mlp_head_1"), dict)
        and "kernel" in params["mlp_head_1"]
    ):
        mlp_hidden = int(params["mlp_head_1"]["kernel"].shape[-1])
    pos_base_grid = None
    if getattr(args, "pos_embed_interpolate", True):
        base_img_sz = int(
            getattr(args, "_train_img_size", None)
            or getattr(args, "img_size", None)
            or 224
        )
        patch_sz = int(getattr(args, "vit_patch_size", None) or 16)
        pos_base_grid = base_img_sz // patch_sz
    return model_classes[args.arch](
        num_classes=backbone_num_classes,
        out_dims=backbone_out_dims,
        mlp_head_hidden_dim=mlp_hidden,
        dtype=dtype,
        patch_size=args.vit_patch_size,
        use_cls_token=has_cls,
        cls_head=has_cls_head,
        cls_mask_patch_queries=cls_mask_pq,
        roi_head=has_roi,
        pooling=args.pooling,
        probe_pooling=getattr(args, "_train_pooling", None),
        pos_embed_base_grid=pos_base_grid,
        attn_softmax_mode=getattr(args, "attn_softmax_mode", "barron"),
    )


def extract_features(args, model, params, batch_stats, split, num_classes):
    n_dev = jax.local_device_count()
    use_center_crop = (split == "train") and bool(getattr(args, "center_crop", True))
    n_last_blocks = int(getattr(args, "n_last_blocks", 1) or 1)
    is_dual = str(getattr(args, "pooling", "")) in (
        "certainty_mean",
        "dual",
        "cls_certainty",
        "cls_dual",
    )
    use_nblocks = n_last_blocks > 1 or is_dual
    target_bs = max(n_dev, (int(args.batch_size) // n_dev) * n_dev)
    ds = load_dataset(
        split=split,
        dataset=args.dataset,
        img_size=args.img_size,
        base_size=args.base_size,
        batch_size=target_bs,
        augs=None,
        seed=args.seed,
        center_crop=use_center_crop,
        shuffle=False,
        drop_remainder=False,
        use_bbox_crop=bool(getattr(args, "use_bbox_crop", False)),
    )
    max_b = int(getattr(args, "max_batches", 0))
    try:
        ds_len = int(len(ds))
    except TypeError:
        ds_len = 0
    if ds_len > 0:
        est_rows = (min(ds_len, max_b) if max_b > 0 else ds_len) * target_bs
    else:
        ds_name = str(getattr(args, "dataset", ""))
        if ds_name == "ILSVRC/imagenet-1k":
            known_n = 50000 if split == "test" else 1281167
        elif ds_name in ("uoft-cs/cifar10", "uoft-cs/cifar100"):
            known_n = 10000 if split == "test" else 50000
        elif ds_name == "bentrevett/caltech-ucsd-birds-200-2011":
            known_n = 5794 if split == "test" else 5994
        else:
            known_n = 0
        est_rows = min(known_n, max_b * target_bs) if (max_b > 0 and known_n > 0) else known_n
    feats_buf: np.ndarray | None = None
    cur_rows = 0
    labels = []
    for step_i, batch in enumerate(tqdm(get_np_dataset(ds), desc=f"features[{split}]")):
        if max_b > 0 and step_i >= max_b:
            break
        raw_imgs = np.asarray(batch["images"])
        raw_lbls = np.asarray(batch["label"]).reshape(-1)
        real_n = int(raw_imgs.shape[0])
        if real_n <= 0:
            continue
        if real_n < target_bs:
            pad_n = target_bs - real_n
            pad_imgs = np.broadcast_to(raw_imgs[-1:], (pad_n, *raw_imgs.shape[1:]))
            raw_imgs = np.concatenate([raw_imgs, pad_imgs], axis=0)
            pad_lbls = np.broadcast_to(raw_lbls[-1:], (pad_n,))
            lbls_padded = np.concatenate([raw_lbls, pad_lbls], axis=0)
        else:
            lbls_padded = raw_lbls
        per_dev = target_bs // n_dev
        images = raw_imgs.reshape((n_dev, per_dev, *raw_imgs.shape[1:]))
        labels_pm = lbls_padded.reshape((n_dev, per_dev))
        if use_nblocks:
            embs = test_step_nblocks(
                params, batch_stats, images, model.apply, n_last_blocks
            )
        else:
            embs, _lin, _logits, _c = test_step(
                params, batch_stats, images, labels_pm, model.apply
            )
        batch_np = np.asarray(jax.device_get(embs), dtype=np.float32).reshape(
            -1, int(embs.shape[-1])
        )[:real_n]
        feat_d = int(batch_np.shape[1])
        if feats_buf is None:
            cap_rows = max(
                real_n,
                est_rows if est_rows > 0 else (max_b * target_bs if max_b > 0 else real_n * 8),
            )
            feats_buf = np.empty((cap_rows, feat_d), dtype=np.float32)
        elif cur_rows + real_n > int(feats_buf.shape[0]):
            new_cap = max(cur_rows + real_n, int(feats_buf.shape[0] * 1.25) + target_bs)
            grown = np.empty((new_cap, feat_d), dtype=np.float32)
            grown[:cur_rows] = feats_buf[:cur_rows]
            del feats_buf
            feats_buf = grown
        feats_buf[cur_rows : cur_rows + real_n] = batch_np
        cur_rows += real_n
        labels.append(raw_lbls)
        del batch_np
    del ds
    if feats_buf is None:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return feats_buf[:cur_rows], np.concatenate(labels, axis=0)


def extract_features_augmented(args, model, params, batch_stats, num_classes):
    n_dev = jax.local_device_count()
    n_last_blocks = int(getattr(args, "n_last_blocks", 1) or 1)
    is_dual = str(getattr(args, "pooling", "")) in (
        "certainty_mean",
        "dual",
        "cls_certainty",
        "cls_dual",
    )
    use_nblocks = n_last_blocks > 1 or is_dual
    eff_canvas = 352 if (args.img_size and int(args.img_size) >= 224) else 0
    ds = load_dataset(
        split="train",
        dataset=args.dataset,
        img_size=args.img_size,
        base_size=args.base_size,
        batch_size=args.batch_size,
        augs=None,
        seed=args.seed,
        center_crop=False,
        shuffle=False,
        preserve_aspect_canvas=eff_canvas,
        use_bbox_crop=bool(getattr(args, "use_bbox_crop", False)),
    )
    n_views = int(args.probe_aug_views)
    max_b = int(getattr(args, "max_batches", 0))
    try:
        ds_len = int(len(ds))
    except TypeError:
        ds_len = 0
    if ds_len > 0:
        est_imgs = (min(ds_len, max_b) if max_b > 0 else ds_len) * int(args.batch_size)
    else:
        known_n = {
            "ILSVRC/imagenet-1k": 1281167,
            "uoft-cs/cifar10": 50000,
            "uoft-cs/cifar100": 50000,
            "bentrevett/caltech-ucsd-birds-200-2011": 5994,
        }.get(str(getattr(args, "dataset", "")), 0)
        est_imgs = (
            min(known_n, max_b * int(args.batch_size))
            if (max_b > 0 and known_n > 0)
            else known_n
        )
    est_rows = est_imgs * n_views
    feats_buf: np.ndarray | None = None
    cur_rows = 0
    labels = []
    key = jax.random.PRNGKey(args.seed + 1000)
    for step_i, batch in enumerate(
        tqdm(get_np_dataset(ds), desc=f"features[train x{n_views}aug]")
    ):
        if max_b > 0 and step_i >= max_b:
            break
        images = np.asarray(batch["images"])
        per_dev = images.shape[0] // n_dev
        images_pm = images.reshape(n_dev, per_dev, *images.shape[1:])
        valid_hw_pm = (
            np.asarray(batch["valid_hw"]).reshape(n_dev, per_dev, 2)
            if "valid_hw" in batch
            else None
        )
        key, sub = jax.random.split(key)
        keys_pm = jax.random.split(sub, n_dev)
        aug = _pmap_probe_augment(
            images_pm,
            keys_pm,
            PROBE_AUGS,
            n_views,
            args.img_size,
            jnp.float32,
            valid_hw_pm,
        )
        aug = aug.reshape(n_dev, per_dev * n_views, *aug.shape[3:])
        if use_nblocks:
            embs = _pmap_embed_nblocks(
                params, batch_stats, aug, model.apply, n_last_blocks
            )
        else:
            embs = _pmap_embed(params, batch_stats, aug, model.apply)
        batch_np = np.asarray(jax.device_get(embs), dtype=np.float32).reshape(
            -1, int(embs.shape[-1])
        )
        real_n = int(batch_np.shape[0])
        feat_d = int(batch_np.shape[1])
        if feats_buf is None:
            cap_rows = max(
                real_n,
                est_rows
                if est_rows > 0
                else (max_b * real_n if max_b > 0 else real_n * 8),
            )
            feats_buf = np.empty((cap_rows, feat_d), dtype=np.float32)
        elif cur_rows + real_n > int(feats_buf.shape[0]):
            new_cap = max(cur_rows + real_n, int(feats_buf.shape[0] * 1.25) + real_n)
            grown = np.empty((new_cap, feat_d), dtype=np.float32)
            grown[:cur_rows] = feats_buf[:cur_rows]
            del feats_buf
            feats_buf = grown
        feats_buf[cur_rows : cur_rows + real_n] = batch_np
        cur_rows += real_n
        labels.append(np.repeat(np.asarray(batch["label"]).reshape(-1), n_views))
        del batch_np
    del ds
    if feats_buf is None:
        return np.empty((0, 0), dtype=np.float32), np.empty((0,), dtype=np.int32)
    return feats_buf[:cur_rows], np.concatenate(labels, axis=0)


def _chunked_mean_inv_std(
    arr: np.ndarray,
    row_indices: np.ndarray | None = None,
    eps: float = 1e-6,
    chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(mu, inv_std)`` in bounded-RAM ``float64`` chunks without copying ``arr``."""
    d = int(arr.shape[1])
    total = int(len(arr) if row_indices is None else len(row_indices))
    if total <= 0:
        return np.zeros((1, d), dtype=np.float32), np.ones((1, d), dtype=np.float32)

    sum_x = np.zeros((d,), dtype=np.float64)
    for s in range(0, total, chunk_size):
        blk = (
            arr[s : s + chunk_size]
            if row_indices is None
            else arr[row_indices[s : s + chunk_size]]
        )
        sum_x += np.sum(np.asarray(blk, dtype=np.float64), axis=0)
    mu = sum_x / float(total)

    sum_sq = np.zeros((d,), dtype=np.float64)
    for s in range(0, total, chunk_size):
        blk = (
            arr[s : s + chunk_size]
            if row_indices is None
            else arr[row_indices[s : s + chunk_size]]
        )
        diff = np.asarray(blk, dtype=np.float64) - mu[None, :]
        sum_sq += np.sum(np.square(diff), axis=0)
    inv_std = 1.0 / (np.sqrt(sum_sq / float(total)) + float(eps))
    return mu[None, :].astype(np.float32), inv_std[None, :].astype(np.float32)


def _build_stratified_train_val_split(
    labels: np.ndarray,
    val_fraction: float,
    seed: int = 42,
    max_val_samples: int = 50000,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve disjoint stratified ``(train_sub_idx, val_sub_idx)`` strictly within labeled train."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = len(y)
    if val_fraction <= 0.0 or n < 4:
        return np.arange(n, dtype=np.int64), np.empty((0,), dtype=np.int64)
    eff_frac = min(float(val_fraction), float(max_val_samples) / float(max(n, 1)))
    rng = np.random.default_rng(seed + 777)
    tr_parts, val_parts = [], []
    for c in np.unique(y):
        c_idx = rng.permutation(np.flatnonzero(y == c))
        if len(c_idx) <= 1:
            tr_parts.append(c_idx)
            continue
        k_val = min(len(c_idx) - 1, max(1, int(round(len(c_idx) * eff_frac))))
        val_parts.append(c_idx[:k_val])
        tr_parts.append(c_idx[k_val:])
    tr_out = np.concatenate(tr_parts, axis=0) if tr_parts else np.arange(n, dtype=np.int64)
    val_out = np.concatenate(val_parts, axis=0) if val_parts else np.empty((0,), dtype=np.int64)
    rng.shuffle(tr_out)
    return tr_out.astype(np.int64), val_out.astype(np.int64)


def solve_multi_head_linear_probe(
    x_train_np: np.ndarray,
    y_train_np: np.ndarray,
    x_test_np: np.ndarray,
    y_test_np: np.ndarray,
    *,
    num_classes: int,
    lrs: list[float],
    wds: list[float],
    epochs: int = 90,
    batch_size: int = 512,
    ce_mode: str = "barron",
    seed: int = 42,
    val_split_fraction: float = 0.10,
    group_size: int = 1,
    verbose: bool = True,
) -> dict:
    """Train ``len(lrs) * len(wds)`` linear probes simultaneously with zero test-set leakage."""
    grid = [(float(lr), float(wd)) for lr in lrs for wd in wds]
    if not grid:
        raise ValueError("Grid of (lrs, wds) must be non-empty.")
    h_count = len(grid)
    d = int(x_train_np.shape[1])
    num_classes = int(num_classes)
    lr_vec = jnp.asarray([g[0] for g in grid], dtype=jnp.float32)
    wd_vec = jnp.asarray([g[1] for g in grid], dtype=jnp.float32)

    def _eval_heads(
        w_all: jax.Array,
        b_all: jax.Array,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        row_idx: np.ndarray | None,
        mu_f32: np.ndarray,
        inv_std_f32: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        mu_d = jnp.asarray(mu_f32, dtype=jnp.float32)
        is_d = jnp.asarray(inv_std_f32, dtype=jnp.float32)
        k5 = min(5, num_classes)

        @jax.jit
        def _eval_chunk(xb, yb, w_p, b_p):
            xs = (xb - mu_d) * is_d
            lg = jnp.einsum("bd,hdc->hbc", xs, w_p) + b_p[:, None, :]
            top1_c = jnp.sum(jnp.argmax(lg, axis=-1) == yb[None, :], axis=-1)
            top5_i = jax.lax.top_k(lg, k=k5)[1]
            top5_c = jnp.sum(jnp.any(top5_i == yb[None, :, None], axis=-1), axis=-1)
            return top1_c, top5_c

        total_n = int(len(x_arr) if row_idx is None else len(row_idx))
        if total_n == 0:
            z = np.zeros((h_count,), dtype=np.float64)
            return z, z
        c1 = np.zeros((h_count,), dtype=np.float64)
        c5 = np.zeros((h_count,), dtype=np.float64)
        step = 1024
        for s in range(0, total_n, step):
            sub_x = (
                x_arr[s : s + step]
                if row_idx is None
                else x_arr[row_idx[s : s + step]]
            )
            sub_y = (
                y_arr[s : s + step]
                if row_idx is None
                else y_arr[row_idx[s : s + step]]
            )
            t1, t5 = _eval_chunk(
                jnp.asarray(sub_x, dtype=jnp.float32),
                jnp.asarray(sub_y, dtype=jnp.int32),
                w_all,
                b_all,
            )
            c1 += np.asarray(t1, dtype=np.float64)
            c5 += np.asarray(t5, dtype=np.float64)
        return c1 / float(total_n), c5 / float(total_n)

    accel_dev = jax.devices()[0]
    x_train_dev = None
    y_train_dev = None

    def _fit_heads(
        row_idx: np.ndarray | None,
        mu_f32: np.ndarray,
        inv_std_f32: np.ndarray,
        tag: str,
    ) -> tuple[jax.Array, jax.Array]:
        n_rows = int(len(x_train_np) if row_idx is None else len(row_idx))
        eff_bs = max(1, min(int(batch_size), n_rows))
        steps_ep = max(1, n_rows // eff_bs)
        tot_steps = max(1, steps_ep * int(epochs))
        mu_d = jnp.asarray(mu_f32, dtype=jnp.float32)
        is_d = jnp.asarray(inv_std_f32, dtype=jnp.float32)

        w_all = jnp.zeros((h_count, d, num_classes), dtype=jnp.float32)
        b_all = jnp.zeros((h_count, num_classes), dtype=jnp.float32)
        tw = jnp.zeros_like(w_all)
        tb = jnp.zeros_like(b_all)

        @jax.jit
        def _step_multi(w_p, b_p, tw_s, tb_s, xb, yb, step_idx):
            xs = (xb - mu_d) * is_d

            def _sum_loss(wp, bp):
                lg = jnp.einsum("bd,hdc->hbc", xs, wp) + bp[:, None, :]
                yr = jnp.broadcast_to(yb[None, :], (h_count, yb.shape[0]))
                if ce_mode == "barron":
                    per_h = jnp.mean(barron_cross_entropy(lg, yr), axis=-1)
                else:
                    per_h = jnp.mean(
                        optax.softmax_cross_entropy_with_integer_labels(lg, yr),
                        axis=-1,
                    )
                return jnp.sum(per_h), per_h

            (_tot, per_h_loss), (gw, gb) = jax.value_and_grad(
                _sum_loss, argnums=(0, 1), has_aux=True
            )(w_p, b_p)
            gw = gw + wd_vec[:, None, None] * w_p
            cos_mul = 0.5 * (
                1.0
                + jnp.cos(
                    jnp.pi
                    * jnp.minimum(step_idx.astype(jnp.float32), float(tot_steps))
                    / float(tot_steps)
                )
            )
            tw_n = gw + 0.9 * tw_s
            tb_n = gb + 0.9 * tb_s
            uw = gw + 0.9 * tw_n
            ub = gb + 0.9 * tb_n
            lr_t = lr_vec * cos_mul
            w_n = w_p - lr_t[:, None, None] * uw
            b_n = b_p - lr_t[:, None] * ub
            return w_n, b_n, tw_n, tb_n, per_h_loss

        scan_chunk = min(32, max(1, steps_ep))

        @jax.jit
        def _scan_steps(carry, batch_seq):
            def _body(c_state, item):
                w_c, b_c, tw_c, tb_c = c_state
                xb_i, yb_i, st_i = item
                w_n, b_n, tw_n, tb_n, l_i = _step_multi(
                    w_c, b_c, tw_c, tb_c, xb_i, yb_i, st_i
                )
                return (w_n, b_n, tw_n, tb_n), l_i

            return jax.lax.scan(_body, carry, batch_seq)

        @jax.jit
        def _scan_epoch_dev(carry, x_dev, y_dev, idx_2d, st_1d):
            def _body(c_state, item):
                w_c, b_c, tw_c, tb_c = c_state
                idx_i, st_i = item
                xb_i = x_dev[idx_i]
                yb_i = y_dev[idx_i]
                w_n, b_n, tw_n, tb_n, l_i = _step_multi(
                    w_c, b_c, tw_c, tb_c, xb_i, yb_i, st_i
                )
                return (w_n, b_n, tw_n, tb_n), l_i

            return jax.lax.scan(_body, carry, (idx_2d, st_1d))

        rng_fit = np.random.default_rng(seed)
        g_step = 0
        last_losses = None
        for ep in range(int(epochs)):
            perm = rng_fit.permutation(n_rows)
            if x_train_dev is not None and y_train_dev is not None:
                used = steps_ep * eff_bs
                sl_all = perm[:used]
                act_all = sl_all if row_idx is None else row_idx[sl_all]
                idx_2d = jax.device_put(
                    np.asarray(act_all, dtype=np.int32).reshape(steps_ep, eff_bs),
                    accel_dev,
                )
                st_1d = jax.device_put(
                    np.arange(g_step, g_step + steps_ep, dtype=np.int32),
                    accel_dev,
                )
                (w_all, b_all, tw, tb), loss_seq = _scan_epoch_dev(
                    (w_all, b_all, tw, tb), x_train_dev, y_train_dev, idx_2d, st_1d
                )
                last_losses = loss_seq[-1]
                g_step += steps_ep
            else:
                n_super = steps_ep // scan_chunk
                for sc in range(n_super):
                    i0 = sc * scan_chunk
                    sl_block = perm[i0 * eff_bs : (i0 + scan_chunk) * eff_bs]
                    act_block = sl_block if row_idx is None else row_idx[sl_block]
                    xb_seq = jnp.asarray(
                        x_train_np[act_block].reshape(scan_chunk, eff_bs, d),
                        dtype=jnp.float32,
                    )
                    yb_seq = jnp.asarray(
                        y_train_np[act_block].reshape(scan_chunk, eff_bs),
                        dtype=jnp.int32,
                    )
                    st_seq = jnp.arange(g_step, g_step + scan_chunk, dtype=jnp.int32)
                    (w_all, b_all, tw, tb), loss_seq = _scan_steps(
                        (w_all, b_all, tw, tb), (xb_seq, yb_seq, st_seq)
                    )
                    last_losses = loss_seq[-1]
                    g_step += scan_chunk
                for i in range(n_super * scan_chunk, steps_ep):
                    sl = perm[i * eff_bs : (i + 1) * eff_bs]
                    if len(sl) == 0:
                        continue
                    actual_idx = sl if row_idx is None else row_idx[sl]
                    w_all, b_all, tw, tb, last_losses = _step_multi(
                        w_all,
                        b_all,
                        tw,
                        tb,
                        jnp.asarray(x_train_np[actual_idx], dtype=jnp.float32),
                        jnp.asarray(y_train_np[actual_idx], dtype=jnp.int32),
                        jnp.asarray(g_step, dtype=jnp.int32),
                    )
                    g_step += 1
            if verbose and ((ep + 1) % 30 == 0 or ep == 0 or ep + 1 == int(epochs)):
                min_l = float(jnp.min(last_losses)) if last_losses is not None else 0.0
                print(
                    f"[{tag}] epoch {ep + 1}/{epochs} min_head_loss={min_l:.4f} ({h_count} heads)",
                    flush=True,
                )
        return w_all, b_all

    @partial(jax.jit, donate_argnums=(0,))
    def _put_rows_dev(buf, blk, start_row):
        return jax.lax.dynamic_update_slice_in_dim(buf, blk, start_row, axis=0)

    if (
        accel_dev.platform != "cpu"
        and len(x_train_np) > 0
        and int(x_train_np.shape[0]) * int(d) * 4 <= 8_500_000_000
    ):
        try:
            n_tot_dev = int(x_train_np.shape[0])
            x_train_dev = jax.device_put(
                jnp.zeros((n_tot_dev, d), dtype=jnp.float32), accel_dev
            )
            upload_step = 65536
            for s_up in range(0, n_tot_dev, upload_step):
                e_up = min(n_tot_dev, s_up + upload_step)
                blk_np = np.ascontiguousarray(x_train_np[s_up:e_up], dtype=np.float32)
                blk_dev = jax.device_put(blk_np, accel_dev)
                x_train_dev = _put_rows_dev(
                    x_train_dev, blk_dev, jnp.asarray(s_up, dtype=jnp.int32)
                )
                del blk_np, blk_dev
            y_train_dev = jax.device_put(
                np.ascontiguousarray(y_train_np, dtype=np.int32), accel_dev
            )
        except (RuntimeError, MemoryError, ValueError):
            x_train_dev = None
            y_train_dev = None

    try:
        val_top1s = np.zeros((h_count,), dtype=np.float64)
        best_h = 0
        g_sz = max(1, int(group_size))
        if h_count > 1 and val_split_fraction > 0.0:
            if g_sz > 1 and len(y_train_np) % g_sz == 0:
                img_y = y_train_np[::g_sz]
                tr_img, val_img = _build_stratified_train_val_split(
                    img_y, val_split_fraction, seed=seed
                )
                offs = np.arange(g_sz, dtype=np.int64)[None, :]
                tr_sub = (tr_img[:, None] * g_sz + offs).reshape(-1)
                val_sub = (val_img[:, None] * g_sz + offs).reshape(-1)
            else:
                tr_sub, val_sub = _build_stratified_train_val_split(
                    y_train_np, val_split_fraction, seed=seed
                )
            if len(val_sub) > 0:
                mu_sub, is_sub = _chunked_mean_inv_std(x_train_np, tr_sub)
                w_sub, b_sub = _fit_heads(tr_sub, mu_sub, is_sub, tag="grid-val-select")
                val_top1s, _ = _eval_heads(
                    w_sub, b_sub, x_train_np, y_train_np, val_sub, mu_sub, is_sub
                )
                best_h = int(np.argmax(val_top1s))
                del w_sub, b_sub

        mu_full, is_full = _chunked_mean_inv_std(x_train_np, None)
        w_full, b_full = _fit_heads(None, mu_full, is_full, tag="grid-full-fit")
        test_top1s, test_top5s = _eval_heads(
            w_full, b_full, x_test_np, y_test_np, None, mu_full, is_full
        )
        del w_full, b_full
    finally:
        x_train_dev = None
        y_train_dev = None
        _gc.collect()

    oracle_h = int(np.argmax(test_top1s))
    grid_rows = [
        {
            "lr": lr_v,
            "wd": wd_v,
            "train_val_top1": float(val_top1s[h_i]),
            "test_top1": float(test_top1s[h_i]),
            "test_top5": float(test_top5s[h_i]),
        }
        for h_i, (lr_v, wd_v) in enumerate(grid)
    ]
    return {
        "test_top1": float(test_top1s[best_h]),
        "test_top5": float(test_top5s[best_h]),
        "selected_lr": float(grid[best_h][0]),
        "selected_wd": float(grid[best_h][1]),
        "train_val_top1": float(val_top1s[best_h]),
        "dino_grid_max_top1": float(test_top1s[oracle_h]),
        "dino_grid_max_top5": float(test_top5s[oracle_h]),
        "dino_oracle_lr": float(grid[oracle_h][0]),
        "dino_oracle_wd": float(grid[oracle_h][1]),
        "grid_results": grid_rows,
    }


def main():
    explicit = _explicit_flags(sys.argv[1:])
    args = parse_args()

    cfg_mod = importlib.import_module(f"configs.{args.config}")
    base = cfg_mod.get_config()

    variables, meta = load_checkpoint(args.weights, weights_only=True)
    effective_explicit = set(explicit)
    if (
        meta is not None
        and meta.get("dataset") is not None
        and base.dataset is not None
        and meta.get("dataset") != base.dataset
    ):
        effective_explicit |= {"num_classes", "img_size", "base_size", "use_bbox_crop"}
    apply_sidecar_defaults(args, meta, effective_explicit)

    args.dataset = base.dataset
    args.img_size = args.img_size or base.img_size
    args.base_size = args.base_size or base.base_size
    num_classes = args.num_classes or base.num_classes
    has_cls = bool(getattr(args, "use_cls_token", True)) or (
        isinstance(variables.get("params"), dict) and "cls_token" in variables["params"]
    )
    cls_mask_pq = bool(has_cls and getattr(args, "cls_mask_patch_queries", True))

    if args.use_trackio:
        init_tracker(
            vars(args),
            project=args.trackio_project,
            name=args.run_name or None,
            default_name=(
                f"probe-{checkpoint_run_tag(args.weights)}"
                f"-f{args.label_fraction}-{args.ce_mode}"
            ),
        )

    try:
        if args.cache_features and os.path.exists(args.cache_features):
            del variables
            print(f"Loading cached features from {args.cache_features} ...")
            cached = np.load(args.cache_features)
            x_train_np = np.asarray(cached["x_train"], dtype=np.float32)
            y_train_np = np.asarray(cached["y_train"], dtype=np.int32)
            x_test_np = np.asarray(cached["x_test"], dtype=np.float32)
            y_test_np = np.asarray(cached["y_test"], dtype=np.int32)
        else:
            raw_params = variables["params"]
            params = replicate(raw_params)
            batch_stats = replicate(variables["batch_stats"])
            model = build_model(args, num_classes, params=raw_params)
            del variables, raw_params

            if args.probe_aug_views > 1:
                x_train, y_train = extract_features_augmented(
                    args, model, params, batch_stats, num_classes
                )
            else:
                x_train, y_train = extract_features(
                    args, model, params, batch_stats, "train", num_classes
                )
            x_test, y_test = extract_features(
                args, model, params, batch_stats, "test", num_classes
            )

            x_train_np = np.asarray(x_train, dtype=np.float32)
            x_test_np = np.asarray(x_test, dtype=np.float32)
            y_train_np = np.asarray(y_train, dtype=np.int32)
            y_test_np = np.asarray(y_test, dtype=np.int32)
            del x_train, x_test
            if args.cache_features:
                os.makedirs(
                    os.path.dirname(os.path.abspath(args.cache_features)),
                    exist_ok=True,
                )
                np.savez(
                    args.cache_features,
                    x_train=x_train_np,
                    y_train=y_train_np,
                    x_test=x_test_np,
                    y_test=y_test_np,
                )
                print(f"Saved cached features to {args.cache_features}")

        if args.label_fraction < 1.0:
            if args.probe_aug_views > 1:
                n_imgs = len(y_train_np) // args.probe_aug_views
                img_labels = y_train_np[:: args.probe_aug_views]
                img_idx = build_stratified_indices(
                    img_labels, args.label_fraction, args.seed
                )
                idx_views = (
                    img_idx[:, None] * args.probe_aug_views
                    + np.arange(args.probe_aug_views, dtype=np.int64)[None, :]
                ).reshape(-1)
                x_train_np = x_train_np[idx_views]
                y_train_np = y_train_np[idx_views]
                print(
                    f"Stratified label_fraction={args.label_fraction}: "
                    f"{len(img_idx)}/{n_imgs} images ({len(y_train_np)} augmented views)."
                )
            else:
                sub_idx = build_stratified_indices(
                    y_train_np, args.label_fraction, args.seed
                )
                print(
                    f"Stratified label_fraction={args.label_fraction}: "
                    f"{len(sub_idx)}/{len(y_train_np)} labeled examples."
                )
                x_train_np = x_train_np[sub_idx]
                y_train_np = y_train_np[sub_idx]

        solve_bs = min(
            args.probe_solve_batch_size or args.batch_size, len(x_train_np)
        )

        if args.probe_lrs or args.probe_wds:
            lrs_list = (
                [float(t.strip()) for t in args.probe_lrs.split(",") if t.strip()]
                if args.probe_lrs
                else [float(args.probe_lr)]
            )
            wds_list = (
                [float(t.strip()) for t in args.probe_wds.split(",") if t.strip()]
                if args.probe_wds
                else [float(args.probe_wd)]
            )
            sweep_res = solve_multi_head_linear_probe(
                x_train_np,
                y_train_np,
                x_test_np,
                y_test_np,
                num_classes=num_classes,
                lrs=lrs_list,
                wds=wds_list,
                epochs=args.probe_epochs,
                batch_size=solve_bs,
                ce_mode=args.ce_mode,
                seed=args.seed,
                val_split_fraction=args.val_split_fraction,
                group_size=max(1, int(args.probe_aug_views)),
                verbose=True,
            )
            test_acc = sweep_res["test_top1"]
            test_top5 = sweep_res["test_top5"]
            print(
                f"OFFLINE LINEAR PROBE (val-selected lr={sweep_res['selected_lr']}, "
                f"wd={sweep_res['selected_wd']}) test top-1: {test_acc:.4f} "
                f"(top-5: {test_top5:.4f} | DINO-grid-max: {sweep_res['dino_grid_max_top1']:.4f})"
            )
            result = {
                "test_top1": test_acc,
                "test_top5": test_top5,
                "weights": args.weights,
                "has_cls_token": has_cls,
                "cls_mask_patch_queries": cls_mask_pq,
                "center_crop": bool(args.center_crop),
                "ce_mode": args.ce_mode,
                "label_fraction": float(args.label_fraction),
                "probe_aug_views": int(args.probe_aug_views),
                "probe_epochs": int(args.probe_epochs),
                "probe_lr": sweep_res["selected_lr"],
                "probe_wd": sweep_res["selected_wd"],
                "train_val_top1": sweep_res["train_val_top1"],
                "dino_grid_max_top1": sweep_res["dino_grid_max_top1"],
                "dino_grid_max_top5": sweep_res["dino_grid_max_top5"],
                "pooling": str(args.pooling),
                "feature_dim": int(x_train_np.shape[-1]),
                "n_last_blocks": int(getattr(args, "n_last_blocks", 1) or 1),
                "n_train": int(len(x_train_np)),
                "grid_results": sweep_res["grid_results"],
            }
        else:
            mu, inv_sigma = _chunked_mean_inv_std(x_train_np, None)
            x_train_np = (x_train_np - mu) * inv_sigma
            x_test_np = (x_test_np - mu) * inv_sigma

            d = x_train_np.shape[-1]
            probe_params = (
                jnp.zeros((d, num_classes), dtype=jnp.float32),
                jnp.zeros((num_classes,), dtype=jnp.float32),
            )

            steps_per_epoch = max(1, len(x_train_np) // solve_bs)
            total_steps = steps_per_epoch * args.probe_epochs
            schedule = optax.cosine_decay_schedule(args.probe_lr, total_steps)
            optimizer = optax.chain(
                optax.add_decayed_weights(args.probe_wd),
                optax.sgd(schedule, momentum=0.9, nesterov=True),
            )
            opt_state = optimizer.init(probe_params)
            ce_mode = args.ce_mode

            @jax.jit
            def probe_step(p_state, o_state, x, y):
                def loss_fn(p):
                    w, b = p
                    logits = x @ w + b
                    if ce_mode == "barron":
                        return barron_cross_entropy(logits, y).mean()
                    return optax.softmax_cross_entropy_with_integer_labels(
                        logits, y
                    ).mean()

                loss, grads = jax.value_and_grad(loss_fn)(p_state)
                updates, o_state = optimizer.update(grads, o_state, p_state)
                p_state = optax.apply_updates(p_state, updates)
                w, b = p_state
                pred = jnp.argmax(x @ w + b, axis=-1)
                return p_state, o_state, loss, (pred == y).mean()

            rng = np.random.default_rng(args.seed)
            loss = jnp.zeros(())
            train_acc = jnp.zeros(())
            for epoch in range(args.probe_epochs):
                perm = rng.permutation(len(x_train_np))
                for i in range(steps_per_epoch):
                    idx = perm[i * solve_bs : (i + 1) * solve_bs]
                    if len(idx) == 0:
                        continue
                    probe_params, opt_state, loss, train_acc = probe_step(
                        probe_params,
                        opt_state,
                        jnp.asarray(x_train_np[idx]),
                        jnp.asarray(y_train_np[idx]),
                    )
                if args.use_trackio:
                    log_metrics(
                        {
                            "probe/train_loss": float(loss),
                            "probe/train_acc": float(train_acc),
                        },
                        step=epoch + 1,
                    )
                if (epoch + 1) % 10 == 0 or epoch == 0:
                    print(
                        f"probe epoch {epoch + 1}/{args.probe_epochs} "
                        f"loss {float(loss):.4f} train acc {float(train_acc):.4f}"
                    )

            w, b = probe_params
            x_test_dev = jnp.asarray(x_test_np)
            y_test_dev = jnp.asarray(y_test_np)
            test_logits = x_test_dev @ w + b
            preds = jnp.argmax(test_logits, axis=-1)
            test_acc = float((preds == y_test_dev).mean())
            top5 = jax.lax.top_k(test_logits, k=min(5, num_classes))[1]
            test_top5 = float(jnp.any(top5 == y_test_dev[:, None], axis=-1).mean())

            print(f"OFFLINE LINEAR PROBE test top-1: {test_acc:.4f} (top-5: {test_top5:.4f})")
            result = {
                "test_top1": test_acc,
                "test_top5": test_top5,
                "weights": args.weights,
                "has_cls_token": has_cls,
                "cls_mask_patch_queries": cls_mask_pq,
                "center_crop": bool(args.center_crop),
                "ce_mode": args.ce_mode,
                "label_fraction": float(args.label_fraction),
                "probe_aug_views": int(args.probe_aug_views),
                "probe_epochs": int(args.probe_epochs),
                "probe_lr": float(args.probe_lr),
                "probe_wd": float(args.probe_wd),
                "pooling": str(args.pooling),
                "feature_dim": int(d),
                "n_last_blocks": int(getattr(args, "n_last_blocks", 1) or 1),
                "n_train": int(len(x_train_np)),
            }

        if args.use_trackio:
            log_metrics(
                {"probe/test_top1": test_acc, "probe/test_top5": test_top5},
                step=args.probe_epochs,
            )
        if args.output_json:
            os.makedirs(
                os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True
            )
            tmp_json = f"{args.output_json}.tmp.{os.getpid()}"
            with open(tmp_json, "w", encoding="utf-8") as jf:
                json.dump(result, jf, indent=2, sort_keys=True)
            os.replace(tmp_json, args.output_json)
    finally:
        if args.use_trackio:
            finish_tracker()


if __name__ == "__main__":
    main()
