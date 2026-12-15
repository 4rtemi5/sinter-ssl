# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Online-augmentation linear probe (protocol-exact DINO / MoCo v3 / iBOT eval).

Forwards freshly augmented views (RandomResizedCrop + horizontal flip on 224px datasets,
or reflect-pad + crop + flip on 32px thumbnails) through the frozen Sinter-SSL backbone
every step, standardizes by center-cropped train feature statistics, and evaluates single
center-crop test top-1 / top-5 with zero test-set leakage.
"""

from __future__ import annotations

import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

_SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_SCRIPTS_DIR)
for _p in (_REPO_ROOT, _SCRIPTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import argparse  # noqa: E402
from functools import partial  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax.jax_utils import replicate  # noqa: E402
from tqdm import tqdm  # noqa: E402

from linear_probe import (  # noqa: E402
    PROBE_AUGS,
    _build_stratified_train_val_split,
    _chunked_mean_inv_std,
    _explicit_flags,
    _pmap_embed,
    _pmap_embed_nblocks,
    _pmap_probe_augment,
    _str2bool,
    apply_sidecar_defaults,
    build_model,
    extract_features,
)
from src.augmentations import normalize  # noqa: E402
from src.barron_softmax import barron_cross_entropy  # noqa: E402
from src.base_config import AugmentationConfig  # noqa: E402
from src.checkpointing import load_checkpoint  # noqa: E402
from src.dataset import get_np_dataset, load_dataset, trim_host_malloc  # noqa: E402
from src.tracking import (  # noqa: E402
    checkpoint_run_tag,
    finish_tracker,
    init_tracker,
    log_metrics,
)

THUMBNAIL_PROBE_AUGS = AugmentationConfig(
    affine=1.0,
    rotation=(0.0, 0.0),
    translation=(-0.125, 0.125),
    shearing=(0.0, 0.0),
    scale=(0.9, 1.1),
    brightness=(0.0, 0.0),
    contrast=(1.0, 1.0),
    saturation=(1.0, 1.0),
    hue=(0.0, 0.0),
    grayscale=0.0,
    flip=0.5,
    crop=0.0,
    blur=0.0,
)


@partial(jax.pmap, static_broadcasted_argnums=[2, 3, 4])
def _pmap_thumbnail_crop_flip(images, key, img_size: int, pad_px: int, out_dtype):
    """Canonical pixel-aligned Pad(pad_px, reflect) + RandomCrop(img_size) + Flip(0.5)."""
    padded = (
        jnp.pad(
            images,
            ((0, 0), (pad_px, pad_px), (pad_px, pad_px), (0, 0)),
            mode="reflect",
        )
        if pad_px > 0
        else images
    )
    max_y = max(0, int(padded.shape[1]) - int(img_size))
    max_x = max(0, int(padded.shape[2]) - int(img_size))
    k_y, k_x, k_f = jax.random.split(key, 3)
    b_n = images.shape[0]
    ys = jax.random.randint(k_y, (b_n,), 0, max_y + 1)
    xs = jax.random.randint(k_x, (b_n,), 0, max_x + 1)
    flips = jax.random.bernoulli(k_f, 0.5, (b_n,))
    ch = int(images.shape[-1])

    def _crop_one(im_p, y0, x0, do_f):
        crop = jax.lax.dynamic_slice(im_p, (y0, x0, 0), (img_size, img_size, ch))
        return jnp.where(do_f, jnp.flip(crop, axis=1), crop)

    out = jax.vmap(_crop_one)(padded, ys, xs, flips)
    if jnp.issubdtype(images.dtype, jnp.integer):
        out_f = out.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
    else:
        out_f = out.astype(jnp.float32)
    return normalize(out_f).astype(out_dtype)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--weights", type=str, required=True)
    p.add_argument("--arch", type=str, default="vit_small")
    p.add_argument("--vit_patch_size", type=int, default=16)
    p.add_argument("--emb_dims", type=int, default=512)
    p.add_argument("--mlp_head_hidden_dim", type=int, default=0)
    p.add_argument("--n_last_blocks", type=int, default=4)
    p.add_argument("--preserve_aspect_canvas", type=int, default=-1)
    p.add_argument("--num_classes", type=int, default=None)
    p.add_argument("--use_cls_token", type=_str2bool, default=True)
    p.add_argument("--cls_mask_patch_queries", type=_str2bool, default=True)
    p.add_argument("--pooling", type=str, default="cls_dual")
    p.add_argument("--pos_embed_interpolate", type=_str2bool, default=True)
    p.add_argument("--attn_softmax_mode", type=str, default="barron")
    p.add_argument("--compute_dtype", type=str, default="bfloat16")
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--base_size", type=int, default=None)
    p.add_argument("--use_bbox_crop", type=_str2bool, default=False)
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--probe_epochs", type=int, default=90)
    p.add_argument("--probe_lr", type=float, default=0.1)
    p.add_argument("--probe_wd", type=float, default=0.0)
    p.add_argument("--probe_lrs", type=str, default=None)
    p.add_argument("--probe_wds", type=str, default=None)
    p.add_argument("--val_split_fraction", type=float, default=0.10)
    p.add_argument(
        "--thumbnail_aug_mode",
        type=str,
        default="pad_crop",
        choices=("pad_crop", "affine"),
    )
    p.add_argument("--center_crop", type=_str2bool, default=True)
    p.add_argument("--ce_mode", type=str, default="barron", choices=("barron", "standard"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use_trackio", type=_str2bool, default=True)
    p.add_argument("--trackio_project", type=str, default="sinter-ssl-probe")
    p.add_argument("--run_name", type=str, default=None)
    p.add_argument("--output_json", type=str, default=None)
    p.add_argument("--max_batches", type=int, default=0)
    return p.parse_args()


def _eval_multi_heads_chunked(
    w_all: jax.Array,
    b_all: jax.Array,
    x_arr,
    y_arr,
    mu_f32: np.ndarray,
    inv_std_f32: np.ndarray,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    h_count = int(w_all.shape[0])
    total_n = int(len(y_arr))
    if total_n == 0:
        z = np.zeros((h_count,), dtype=np.float64)
        return z, z
    mu_d = jnp.asarray(mu_f32, dtype=jnp.float32)
    is_d = jnp.asarray(inv_std_f32, dtype=jnp.float32)
    k5 = min(5, int(num_classes))

    @jax.jit
    def _eval_chunk(xb, yb, wp, bp):
        xs = (xb - mu_d) * is_d
        lg = jnp.einsum("bd,hdc->hbc", xs, wp) + bp[:, None, :]
        t1 = jnp.sum(jnp.argmax(lg, axis=-1) == yb[None, :], axis=-1)
        top5_i = jax.lax.top_k(lg, k=k5)[1]
        t5 = jnp.sum(jnp.any(top5_i == yb[None, :, None], axis=-1), axis=-1)
        return t1, t5

    c1 = np.zeros((h_count,), dtype=np.float64)
    c5 = np.zeros((h_count,), dtype=np.float64)
    for s in range(0, total_n, 1024):
        xb = jnp.asarray(np.asarray(x_arr[s : s + 1024], dtype=np.float32))
        yb = jnp.asarray(np.asarray(y_arr[s : s + 1024], dtype=np.int32))
        t1, t5 = _eval_chunk(xb, yb, w_all, b_all)
        c1 += np.asarray(t1, dtype=np.float64)
        c5 += np.asarray(t5, dtype=np.float64)
    return c1 / float(total_n), c5 / float(total_n)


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
            default_name=f"probe-aug-{checkpoint_run_tag(args.weights)}-{args.ce_mode}",
        )

    try:
        n_dev = jax.local_device_count()
        raw_params = variables["params"]
        params = replicate(raw_params)
        batch_stats = replicate(variables["batch_stats"])
        model = build_model(args, num_classes, params=raw_params)
        del variables, raw_params

        print("stats pass: center-crop train features for mu/sigma ...")
        x_stats, y_stats = extract_features(
            args, model, params, batch_stats, "train", num_classes
        )
        n_train_samples = int(x_stats.shape[0])
        mu_np, inv_sigma_np = _chunked_mean_inv_std(x_stats, None)
        d = int(mu_np.shape[-1])

        use_multi = bool(args.probe_lrs or args.probe_wds)
        grid: list[tuple[float, float]] = []
        has_val_holdout = False
        is_val_mask: np.ndarray | None = None
        x_val_holdout: np.ndarray | None = None
        y_val_holdout: np.ndarray | None = None
        mu_sub_np = mu_np
        inv_sigma_sub_np = inv_sigma_np

        if use_multi:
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
            grid = [(lr_v, wd_v) for lr_v in lrs_list for wd_v in wds_list]
            if not grid:
                raise ValueError("Grid of (--probe_lrs, --probe_wds) must be non-empty.")
            if len(grid) > 1 and args.val_split_fraction > 0.0:
                tr_sub_idx, val_sub_idx = _build_stratified_train_val_split(
                    y_stats, args.val_split_fraction, seed=args.seed
                )
                if len(val_sub_idx) > 0:
                    has_val_holdout = True
                    mu_sub_np, inv_sigma_sub_np = _chunked_mean_inv_std(x_stats, tr_sub_idx)
                    x_val_holdout = np.asarray(x_stats[val_sub_idx], dtype=np.float32)
                    y_val_holdout = np.asarray(y_stats[val_sub_idx], dtype=np.int32)
                    is_val_mask = np.zeros(n_train_samples, dtype=bool)
                    is_val_mask[val_sub_idx] = True
        del x_stats, y_stats
        trim_host_malloc()

        eff_canvas = (
            int(args.preserve_aspect_canvas)
            if int(args.preserve_aspect_canvas) >= 0
            else (352 if (args.img_size and int(args.img_size) >= 224) else 0)
        )
        n_last_blocks = int(getattr(args, "n_last_blocks", 1) or 1)
        is_dual = str(getattr(args, "pooling", "")) in (
            "certainty_mean",
            "dual",
            "cls_certainty",
            "cls_dual",
        )
        use_nblocks = n_last_blocks > 1 or is_dual
        ds = load_dataset(
            split="train",
            dataset=args.dataset,
            img_size=args.img_size,
            base_size=args.base_size,
            batch_size=args.batch_size,
            augs=None,
            seed=args.seed,
            center_crop=False,
            preserve_aspect_canvas=eff_canvas,
            include_index=has_val_holdout,
            use_bbox_crop=bool(getattr(args, "use_bbox_crop", False)),
        )
        _train_sizes = {
            "ILSVRC/imagenet-1k": 1281167,
            "uoft-cs/cifar10": 50000,
            "uoft-cs/cifar100": 50000,
            "bentrevett/caltech-ucsd-birds-200-2011": 5994,
        }
        train_total = _train_sizes.get(args.dataset, n_train_samples)
        steps_per_epoch = max(1, train_total // args.batch_size)
        if args.max_batches > 0:
            steps_per_epoch = min(steps_per_epoch, args.max_batches)
        total_steps = max(1, steps_per_epoch * args.probe_epochs)
        ce_mode = args.ce_mode
        aug_dtype = (
            jnp.bfloat16 if args.compute_dtype == "bfloat16" else jnp.float32
        )
        active_probe_augs = (
            THUMBNAIL_PROBE_AUGS if args.img_size <= 64 else PROBE_AUGS
        )
        use_thumb_pad_crop = (
            int(args.img_size) <= 64
            and getattr(args, "thumbnail_aug_mode", "pad_crop") == "pad_crop"
        )
        thumb_pad_px = max(1, int(args.img_size) // 8)

        if use_multi:
            h_count = len(grid)
            lr_vec = jnp.asarray([g[0] for g in grid], dtype=jnp.float32)
            wd_vec = jnp.asarray([g[1] for g in grid], dtype=jnp.float32)
            mu_full_d = jnp.asarray(mu_np, dtype=jnp.float32)
            is_full_d = jnp.asarray(inv_sigma_np, dtype=jnp.float32)
            mu_sub_d = jnp.asarray(mu_sub_np, dtype=jnp.float32)
            is_sub_d = jnp.asarray(inv_sigma_sub_np, dtype=jnp.float32)

            w_full = jnp.zeros((h_count, d, num_classes), dtype=jnp.float32)
            b_full = jnp.zeros((h_count, num_classes), dtype=jnp.float32)
            tw_full = jnp.zeros_like(w_full)
            tb_full = jnp.zeros_like(b_full)

            w_sub = jnp.zeros_like(w_full) if has_val_holdout else None
            b_sub = jnp.zeros_like(b_full) if has_val_holdout else None
            tw_sub = jnp.zeros_like(w_full) if has_val_holdout else None
            tb_sub = jnp.zeros_like(b_full) if has_val_holdout else None

            @jax.jit
            def _step_multi_masked(
                w_p, b_p, tw_s, tb_s, x_raw, y, mask_f32, mu_d, is_d, step_idx
            ):
                xs = (x_raw - mu_d) * is_d
                denom = jnp.maximum(jnp.sum(mask_f32), 1.0)
                active = jnp.sum(mask_f32) > 0.0

                def _sum_loss(wp, bp):
                    lg = jnp.einsum("bd,hdc->hbc", xs, wp) + bp[:, None, :]
                    yr = jnp.broadcast_to(y[None, :], (h_count, y.shape[0]))
                    if ce_mode == "barron":
                        ce = barron_cross_entropy(lg, yr)
                    else:
                        ce = optax.softmax_cross_entropy_with_integer_labels(lg, yr)
                    per_h = jnp.sum(ce * mask_f32[None, :], axis=-1) / denom
                    return jnp.sum(per_h), (per_h, lg)

                (_tot, (per_h_loss, lg_out)), (gw, gb) = jax.value_and_grad(
                    _sum_loss, argnums=(0, 1), has_aux=True
                )(w_p, b_p)
                gw = gw + wd_vec[:, None, None] * w_p
                cos_mul = 0.5 * (
                    1.0
                    + jnp.cos(
                        jnp.pi
                        * jnp.minimum(step_idx.astype(jnp.float32), float(total_steps))
                        / float(total_steps)
                    )
                )
                tw_n = jnp.where(active, gw + 0.9 * tw_s, tw_s)
                tb_n = jnp.where(active, gb + 0.9 * tb_s, tb_s)
                uw = gw + 0.9 * tw_n
                ub = gb + 0.9 * tb_n
                lr_t = lr_vec * cos_mul
                w_n = jnp.where(active, w_p - lr_t[:, None, None] * uw, w_p)
                b_n = jnp.where(active, b_p - lr_t[:, None] * ub, b_p)
                acc_h = (
                    jnp.sum(
                        (jnp.argmax(lg_out, axis=-1) == y[None, :]).astype(jnp.float32)
                        * mask_f32[None, :],
                        axis=-1,
                    )
                    / denom
                )
                return w_n, b_n, tw_n, tb_n, jnp.min(per_h_loss), jnp.max(acc_h)

            key = jax.random.PRNGKey(args.seed + 2000)
            g_step_full = 0
            g_step_sub = 0
            for epoch in range(args.probe_epochs):
                losses, accs = [], []
                for step_i, batch in enumerate(
                    tqdm(
                        get_np_dataset(ds),
                        total=steps_per_epoch,
                        desc=f"probe-aug[{h_count} heads] epoch {epoch + 1}/{args.probe_epochs}",
                    )
                ):
                    if args.max_batches > 0 and step_i >= args.max_batches:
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
                    if use_thumb_pad_crop:
                        aug = _pmap_thumbnail_crop_flip(
                            images_pm,
                            keys_pm,
                            int(args.img_size),
                            thumb_pad_px,
                            aug_dtype,
                        )
                    else:
                        aug = _pmap_probe_augment(
                            images_pm,
                            keys_pm,
                            active_probe_augs,
                            1,
                            args.img_size,
                            aug_dtype,
                            valid_hw_pm,
                        )
                        aug = aug.reshape(n_dev, per_dev, *aug.shape[3:])
                    if use_nblocks:
                        embs = _pmap_embed_nblocks(
                            params, batch_stats, aug, model.apply, n_last_blocks
                        )
                    else:
                        embs = _pmap_embed(params, batch_stats, aug, model.apply)
                    x_raw = embs.astype(jnp.float32).reshape(-1, embs.shape[-1])
                    y = jnp.asarray(np.asarray(batch["label"]).reshape(-1), dtype=jnp.int32)
                    ones_m = jnp.ones((x_raw.shape[0],), dtype=jnp.float32)
                    w_full, b_full, tw_full, tb_full, min_loss, max_acc = _step_multi_masked(
                        w_full,
                        b_full,
                        tw_full,
                        tb_full,
                        x_raw,
                        y,
                        ones_m,
                        mu_full_d,
                        is_full_d,
                        jnp.asarray(g_step_full, dtype=jnp.int32),
                    )
                    g_step_full += 1
                    if has_val_holdout and is_val_mask is not None and "index" in batch:
                        idx_b = np.asarray(batch["index"]).reshape(-1)
                        in_bounds = (idx_b >= 0) & (idx_b < len(is_val_mask))
                        safe_idx = np.clip(idx_b, 0, max(0, len(is_val_mask) - 1))
                        tr_m_np = np.where(in_bounds, ~is_val_mask[safe_idx], True).astype(
                            np.float32
                        )
                        w_sub, b_sub, tw_sub, tb_sub, _, _ = _step_multi_masked(
                            w_sub,
                            b_sub,
                            tw_sub,
                            tb_sub,
                            x_raw,
                            y,
                            jnp.asarray(tr_m_np),
                            mu_sub_d,
                            is_sub_d,
                            jnp.asarray(g_step_sub, dtype=jnp.int32),
                        )
                        g_step_sub += 1
                    losses.append(float(min_loss))
                    accs.append(float(max_acc))
                mean_loss = float(np.mean(losses))
                mean_acc = float(np.mean(accs))
                print(
                    f"probe-aug[{h_count} heads] epoch {epoch + 1}/{args.probe_epochs} "
                    f"min_loss {mean_loss:.4f} max_train_acc {mean_acc:.4f}",
                    flush=True,
                )
                if args.use_trackio:
                    log_metrics(
                        {
                            "probe_aug/train_loss": mean_loss,
                            "probe_aug/train_acc": mean_acc,
                        },
                        step=epoch + 1,
                    )

            val_top1s = np.zeros((h_count,), dtype=np.float64)
            best_h = 0
            if (
                has_val_holdout
                and w_sub is not None
                and b_sub is not None
                and x_val_holdout is not None
                and y_val_holdout is not None
            ):
                val_top1s, _ = _eval_multi_heads_chunked(
                    w_sub,
                    b_sub,
                    x_val_holdout,
                    y_val_holdout,
                    mu_sub_np,
                    inv_sigma_sub_np,
                    num_classes,
                )
                best_h = int(np.argmax(val_top1s))
                del w_sub, b_sub, x_val_holdout, y_val_holdout
                trim_host_malloc()

            x_test, y_test = extract_features(
                args, model, params, batch_stats, "test", num_classes
            )
            test_top1s, test_top5s = _eval_multi_heads_chunked(
                w_full, b_full, x_test, y_test, mu_np, inv_sigma_np, num_classes
            )
            del w_full, b_full
            oracle_h = int(np.argmax(test_top1s))
            test_acc = float(test_top1s[best_h])
            test_top5 = float(test_top5s[best_h])
            grid_rows = [
                {
                    "lr": float(lr_v),
                    "wd": float(wd_v),
                    "train_val_top1": float(val_top1s[h_i]),
                    "test_top1": float(test_top1s[h_i]),
                    "test_top5": float(test_top5s[h_i]),
                }
                for h_i, (lr_v, wd_v) in enumerate(grid)
            ]
            print(
                f"ONLINE-AUG LINEAR PROBE (val-selected lr={grid[best_h][0]}, wd={grid[best_h][1]}) "
                f"test top-1: {test_acc:.4f} (top-5: {test_top5:.4f} | "
                f"DINO-grid-max: {float(test_top1s[oracle_h]):.4f})",
                flush=True,
            )
            result = {
                "test_top1": test_acc,
                "test_top5": test_top5,
                "weights": args.weights,
                "has_cls_token": has_cls,
                "cls_mask_patch_queries": cls_mask_pq,
                "probe_epochs": int(args.probe_epochs),
                "probe_lr": float(grid[best_h][0]),
                "probe_wd": float(grid[best_h][1]),
                "train_val_top1": float(val_top1s[best_h]),
                "dino_grid_max_top1": float(test_top1s[oracle_h]),
                "dino_grid_max_top5": float(test_top5s[oracle_h]),
                "ce_mode": args.ce_mode,
                "center_crop_stats": bool(args.center_crop),
                "pooling": str(args.pooling),
                "feature_dim": d,
                "n_last_blocks": n_last_blocks,
                "grid_results": grid_rows,
            }
        else:
            mu = jnp.asarray(mu_np, dtype=jnp.float32)
            inv_sigma = jnp.asarray(inv_sigma_np, dtype=jnp.float32)
            probe_params = (
                jnp.zeros((d, num_classes), dtype=jnp.float32),
                jnp.zeros((num_classes,), dtype=jnp.float32),
            )
            schedule = optax.cosine_decay_schedule(args.probe_lr, total_steps)
            optimizer = optax.chain(
                optax.add_decayed_weights(args.probe_wd),
                optax.sgd(schedule, momentum=0.9, nesterov=True),
            )
            opt_state = optimizer.init(probe_params)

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

            key = jax.random.PRNGKey(args.seed + 2000)
            for epoch in range(args.probe_epochs):
                losses, accs = [], []
                for step_i, batch in enumerate(
                    tqdm(
                        get_np_dataset(ds),
                        total=steps_per_epoch,
                        desc=f"probe-aug epoch {epoch + 1}/{args.probe_epochs}",
                    )
                ):
                    if args.max_batches > 0 and step_i >= args.max_batches:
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
                    if use_thumb_pad_crop:
                        aug = _pmap_thumbnail_crop_flip(
                            images_pm,
                            keys_pm,
                            int(args.img_size),
                            thumb_pad_px,
                            aug_dtype,
                        )
                    else:
                        aug = _pmap_probe_augment(
                            images_pm,
                            keys_pm,
                            active_probe_augs,
                            1,
                            args.img_size,
                            aug_dtype,
                            valid_hw_pm,
                        )
                        aug = aug.reshape(n_dev, per_dev, *aug.shape[3:])
                    if use_nblocks:
                        embs = _pmap_embed_nblocks(
                            params, batch_stats, aug, model.apply, n_last_blocks
                        )
                    else:
                        embs = _pmap_embed(params, batch_stats, aug, model.apply)
                    x = embs.astype(jnp.float32).reshape(-1, embs.shape[-1])
                    x = (x - mu) * inv_sigma
                    y = jnp.asarray(np.asarray(batch["label"]).reshape(-1))
                    probe_params, opt_state, loss, train_acc = probe_step(
                        probe_params, opt_state, x, y
                    )
                    losses.append(float(loss))
                    accs.append(float(train_acc))
                mean_loss = float(np.mean(losses))
                mean_acc = float(np.mean(accs))
                print(
                    f"probe-aug epoch {epoch + 1}/{args.probe_epochs} "
                    f"loss {mean_loss:.4f} train acc {mean_acc:.4f}",
                    flush=True,
                )
                if args.use_trackio:
                    log_metrics(
                        {
                            "probe_aug/train_loss": mean_loss,
                            "probe_aug/train_acc": mean_acc,
                        },
                        step=epoch + 1,
                    )

            x_test, y_test = extract_features(
                args, model, params, batch_stats, "test", num_classes
            )
            x_test_dev = (jnp.asarray(np.asarray(x_test, dtype=np.float32)) - mu) * inv_sigma
            y_test_dev = jnp.asarray(np.asarray(y_test, dtype=np.int32))
            w, b = probe_params
            test_logits = x_test_dev @ w + b
            test_acc = float((jnp.argmax(test_logits, axis=-1) == y_test_dev).mean())
            top5 = jax.lax.top_k(test_logits, k=min(5, num_classes))[1]
            test_top5 = float(jnp.any(top5 == y_test_dev[:, None], axis=-1).mean())

            print(
                f"ONLINE-AUG LINEAR PROBE test top-1: {test_acc:.4f} (top-5: {test_top5:.4f})",
                flush=True,
            )
            result = {
                "test_top1": test_acc,
                "test_top5": test_top5,
                "weights": args.weights,
                "has_cls_token": has_cls,
                "cls_mask_patch_queries": cls_mask_pq,
                "probe_epochs": int(args.probe_epochs),
                "probe_lr": float(args.probe_lr),
                "probe_wd": float(args.probe_wd),
                "ce_mode": args.ce_mode,
                "center_crop_stats": bool(args.center_crop),
                "pooling": str(args.pooling),
                "feature_dim": d,
                "n_last_blocks": n_last_blocks,
            }

        if args.use_trackio:
            log_metrics(
                {"probe_aug/test_top1": test_acc, "probe_aug/test_top5": test_top5},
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
