# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""RoI crop-overlap patch correspondence loss in unnormalized Euclidean space (Option 3A).

Aligns foreground-gated local crop spatial tokens (e.g. ``6x6``) passed through a
1-homogeneous radial-norm-preserving residual predictor toward ``stop_gradient`` bilinearly
RoI-sampled global crop spatial tokens (e.g. ``14x14``) at exact overlapping source-image
coordinates ``(y0, x0, h, w, flip)``, using polar-decoupled Euclidean discrepancy so
imperfect cross-crop directional alignment never shrinks foreground radial norms.
"""

from __future__ import annotations

import math

from typing import Callable

import jax
import jax.numpy as jnp


def _infer_square_grid(num_tokens: int) -> tuple[int, int]:
    side = int(math.isqrt(int(num_tokens)))
    if side * side != int(num_tokens) or side < 1:
        raise ValueError(
            f"RoI patch alignment requires a square spatial patch grid, got T={num_tokens}."
        )
    return side, side


def sample_stopgrad_global_roi_targets(
    patch_g: jax.Array,
    boxes_g: jax.Array,
    boxes_l: jax.Array,
    *,
    grid_h_l: int,
    grid_w_l: int,
    return_true_energy: bool = False,
) -> (
    tuple[jax.Array, jax.Array, jax.Array]
    | tuple[jax.Array, jax.Array, jax.Array, jax.Array]
):
    """Bilinearly sample stop-gradient ``patch_g (B, G, T_G, D)`` at ``boxes_l (B, L, 5)`` patch centers.

    All box coordinates ``(y0, x0, h, w, flip)`` are normalized in ``[0, 1]`` relative to
    the valid source image ``[0:valid_h, 0:valid_w]``, with ``flip in {0.0, 1.0}`` denoting
    horizontal ``flip_left_right`` applied after cropping.

    Returns:
        ``(target_vec, c_targ_bar, has_overlap)`` (or 4-tuple with ``e_targ_true`` when
        ``return_true_energy=True``, all ``stop_gradient``):
        - ``target_vec``: ``(B, L, T_L, D)`` certainty-weighted average over overlapping globals,
        - ``c_targ_bar``: ``(B, L, T_L)`` mean global token certainty over overlapping globals,
        - ``has_overlap``: ``(B, L, T_L)`` boolean mask of local tokens inside >= 1 global crop.
    """
    patch_g_sg = jax.lax.stop_gradient(patch_g.astype(jnp.float32))
    bg_sg = jax.lax.stop_gradient(boxes_g.astype(jnp.float32))
    bl_sg = jax.lax.stop_gradient(boxes_l.astype(jnp.float32))

    B, G, T_G, D = patch_g_sg.shape
    L = int(bl_sg.shape[1])
    H_G, W_G = _infer_square_grid(T_G)
    fg_all = patch_g_sg.reshape(B, G, H_G, W_G, D)

    T_L = int(grid_h_l) * int(grid_w_l)
    u_1d = (jnp.arange(int(grid_h_l), dtype=jnp.float32) + 0.5) / float(grid_h_l)
    v_1d = (jnp.arange(int(grid_w_l), dtype=jnp.float32) + 0.5) / float(grid_w_l)
    uu, vv = jnp.meshgrid(u_1d, v_1d, indexing="ij")
    u_tok = uu.reshape(T_L)  # (T_L,)
    v_tok = vv.reshape(T_L)  # (T_L,)

    y0_l = bl_sg[:, :, 0:1]  # (B, L, 1)
    x0_l = bl_sg[:, :, 1:2]
    h_l = bl_sg[:, :, 2:3]
    w_l = bl_sg[:, :, 3:4]
    flip_l = bl_sg[:, :, 4:5]

    v_unflip_l = jnp.where(
        flip_l > 0.5, 1.0 - v_tok[None, None, :], v_tok[None, None, :]
    )  # (B, L, T_L)
    Y_src = y0_l + u_tok[None, None, :] * h_l  # (B, L, T_L)
    X_src = x0_l + v_unflip_l * w_l  # (B, L, T_L)

    target_vec_sum = jnp.zeros((B, L, T_L, D), dtype=jnp.float32)
    target_e_sum = jnp.zeros((B, L, T_L), dtype=jnp.float32)
    target_w_sum = jnp.zeros((B, L, T_L), dtype=jnp.float32)
    overlap_cnt = jnp.zeros((B, L, T_L), dtype=jnp.float32)
    b_idx = jnp.arange(B, dtype=jnp.int32)[:, None, None]

    for g_idx in range(G):
        y0_g = bg_sg[:, g_idx, 0:1, None]  # (B, 1, 1)
        x0_g = bg_sg[:, g_idx, 1:2, None]
        h_g = jnp.maximum(bg_sg[:, g_idx, 2:3, None], 1e-6)
        w_g = jnp.maximum(bg_sg[:, g_idx, 3:4, None], 1e-6)
        flip_g = bg_sg[:, g_idx, 4:5, None]

        u_in_g = (Y_src - y0_g) / h_g  # (B, L, T_L)
        v_in_g_unflip = (X_src - x0_g) / w_g  # (B, L, T_L)
        in_bounds = (
            (u_in_g >= 0.0)
            & (u_in_g <= 1.0)
            & (v_in_g_unflip >= 0.0)
            & (v_in_g_unflip <= 1.0)
        )
        v_in_g = jnp.where(flip_g > 0.5, 1.0 - v_in_g_unflip, v_in_g_unflip)

        gy = jnp.clip(u_in_g * float(H_G) - 0.5, 0.0, float(max(H_G - 1, 0)))
        gx = jnp.clip(v_in_g * float(W_G) - 0.5, 0.0, float(max(W_G - 1, 0)))

        y0_i = jnp.clip(jnp.floor(gy).astype(jnp.int32), 0, max(H_G - 1, 0))
        y1_i = jnp.clip(y0_i + 1, 0, max(H_G - 1, 0))
        x0_i = jnp.clip(jnp.floor(gx).astype(jnp.int32), 0, max(W_G - 1, 0))
        x1_i = jnp.clip(x0_i + 1, 0, max(W_G - 1, 0))

        wy = (gy - y0_i.astype(jnp.float32))[..., None]
        wx = (gx - x0_i.astype(jnp.float32))[..., None]

        fg = fg_all[:, g_idx]  # (B, H_G, W_G, D)
        f00 = fg[b_idx, y0_i, x0_i]
        f01 = fg[b_idx, y0_i, x1_i]
        f10 = fg[b_idx, y1_i, x0_i]
        f11 = fg[b_idx, y1_i, x1_i]
        sampled_g = (f00 * (1.0 - wx) + f01 * wx) * (1.0 - wy) + (
            f10 * (1.0 - wx) + f11 * wx
        ) * wy  # (B, L, T_L, D)

        eg_grid = jnp.mean(jnp.square(fg), axis=-1)  # (B, H_G, W_G)
        wy_s = wy[..., 0]
        wx_s = wx[..., 0]
        e00 = eg_grid[b_idx, y0_i, x0_i]
        e01 = eg_grid[b_idx, y0_i, x1_i]
        e10 = eg_grid[b_idx, y1_i, x0_i]
        e11 = eg_grid[b_idx, y1_i, x1_i]
        e_sampled_g = (e00 * (1.0 - wx_s) + e01 * wx_s) * (1.0 - wy_s) + (
            e10 * (1.0 - wx_s) + e11 * wx_s
        ) * wy_s  # (B, L, T_L), Jensen-shrinkage-free!

        z_g = jnp.mean(jnp.square(sampled_g), axis=-1)
        c_g = z_g / (1.0 + z_g)
        w_g_tok = jnp.where(in_bounds, jnp.maximum(c_g, 1e-6), 0.0)

        target_vec_sum = target_vec_sum + w_g_tok[..., None] * sampled_g
        target_e_sum = target_e_sum + w_g_tok * e_sampled_g
        target_w_sum = target_w_sum + w_g_tok
        overlap_cnt = overlap_cnt + in_bounds.astype(jnp.float32)

    has_overlap = overlap_cnt > 0.0
    target_vec = target_vec_sum / jnp.maximum(target_w_sum[..., None], 1e-8)
    c_targ_bar = jnp.where(
        has_overlap, target_w_sum / jnp.maximum(overlap_cnt, 1.0), 0.0
    )
    if return_true_energy:
        e_targ_true = jnp.where(
            has_overlap, target_e_sum / jnp.maximum(target_w_sum, 1e-8), 0.0
        )
        return (
            jax.lax.stop_gradient(target_vec),
            jax.lax.stop_gradient(c_targ_bar),
            has_overlap,
            jax.lax.stop_gradient(e_targ_true),
        )
    return (
        jax.lax.stop_gradient(target_vec),
        jax.lax.stop_gradient(c_targ_bar),
        has_overlap,
    )


def compute_roi_patch_align_loss(
    patch_g: jax.Array,
    patch_l: jax.Array,
    pred_l: jax.Array | None,
    crop_boxes: jax.Array,
    *,
    predictor_fn: Callable[[jax.Array], jax.Array] | None = None,
    alpha: float = 0.9,
    batch_chunk_size: int = 64,
    pmap_axis_name: str | None = None,
    roi_scale: jax.Array | float = 1.0,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute certainty-weighted Cauchy-Barron ``log1p`` RoI patch alignment loss.

    Args:
        patch_g: Global crop spatial tokens ``(B, G, T_G, D)`` (treated as ``stop_gradient``).
        patch_l: Local crop spatial tokens ``(B, L, T_L, D)`` BEFORE ``roi_predictor_forward``
            (carries live trunk gradients when ``predictor_fn`` is provided; ``stop_gradient``
            is applied internally for local token foreground certainty ``c_loc``).
        pred_l: Optional pre-computed predictor-projected local tokens ``(B, L, T_L, D)``.
            Pass ``None`` together with ``predictor_fn`` to evaluate the predictor inside
            each rematerialized ``batch_chunk_size`` micro-batch (`< 0.18 GiB` peak VRAM).
        crop_boxes: Realized crop boxes ``(B, G + L, 5)`` ``(y0, x0, h, w, flip)``.
        predictor_fn: Optional callable mapping ``(B_c, L, T_L, D) -> (B_c, L, T_L, D)``.
        alpha: Cauchy-Barron heavy-tail degree parameter.
        batch_chunk_size: Micro-batch size along ``B`` to cap transient VRAM ``< 0.18 GiB``.
        pmap_axis_name: Optional ``pmap`` axis name (e.g. ``"batch"``) for exact multi-GPU
            weight denominator synchronization.
    """
    if pred_l is None and predictor_fn is None:
        raise ValueError(
            "compute_roi_patch_align_loss requires either pred_l or predictor_fn."
        )
    B, G, _T_G, D = patch_g.shape
    L, T_L = int(patch_l.shape[1]), int(patch_l.shape[2])
    if L < 1 or G < 1:
        z = jnp.zeros((), dtype=jnp.float32)
        return z, {
            "roi_loss": z,
            "roi_overlap_frac": z,
            "roi_weight_mean": z,
        }
    if crop_boxes.shape != (B, G + L, 5):
        raise ValueError(
            f"crop_boxes must have shape {(B, G + L, 5)}, got {crop_boxes.shape}."
        )

    H_L, W_L = _infer_square_grid(T_L)
    boxes_g = crop_boxes[:, :G, :]
    boxes_l = crop_boxes[:, G : G + L, :]

    def _chunk_terms(pg_c, pl_c, pr_c_opt, bg_c, bl_c, valid_b):
        targ_vec_raw, c_targ, has_ov, e_true = sample_stopgrad_global_roi_targets(
            pg_c, bg_c, bl_c, grid_h_l=H_L, grid_w_l=W_L, return_true_energy=True
        )
        pg_sg = jax.lax.stop_gradient(pg_c.astype(jnp.float32))
        e_glob_tok = jnp.mean(jnp.square(pg_sg), axis=-1)  # (B_c, G, T_G)
        e_mean_b = jnp.mean(e_glob_tok, axis=(1, 2), keepdims=True)  # (B_c, 1, 1)
        e_std_b = jnp.std(e_glob_tok, axis=(1, 2), keepdims=True)  # (B_c, 1, 1)
        fg_denom = e_std_b + 0.01 * jnp.maximum(e_mean_b, 1e-4) + 1e-6
        fg_gate = 0.5 * jnp.clip((e_true - e_mean_b) / fg_denom, 0.0, 2.0)

        # Restore target radial norm to un-shrunk e_true (cancels Jensen norm loss across 4 globals)
        z_raw = jnp.mean(jnp.square(targ_vec_raw), axis=-1, keepdims=True)
        rad_restore = jnp.sqrt(e_true[..., None] / jnp.maximum(z_raw, 1e-8))
        targ_vec = jax.lax.stop_gradient(
            jnp.where(z_raw > 1e-8, targ_vec_raw * rad_restore, targ_vec_raw)
        )

        pl_f32 = pl_c.astype(jnp.float32)
        z_l = jnp.mean(jnp.square(jax.lax.stop_gradient(pl_f32)), axis=-1)
        c_l = z_l / (1.0 + z_l)
        valid_mask = has_ov & valid_b[:, None, None]
        tok_w = jax.lax.stop_gradient(
            jnp.where(valid_mask, fg_gate * c_l * c_targ, 0.0)
        )  # (B_c, L, T_L)

        # Tangent-project local tokens before predictor & 0-homogeneous directional alignment
        # so RoI correspondence supplies pure angular part alignment with ZERO radial force
        # on spatial token norms (preserving certainty_pool / enc_cmag radial saliency!).
        pl_norm = jnp.linalg.norm(pl_f32, axis=-1, keepdims=True)
        pl_iso = (
            pl_f32 * (jax.lax.stop_gradient(pl_norm) / jnp.maximum(pl_norm, 1e-8))
        ).astype(pl_c.dtype)
        pr_c = predictor_fn(pl_iso) if predictor_fn is not None else pr_c_opt
        pr_f32 = pr_c.astype(jnp.float32)
        r_p = jnp.sqrt(jnp.mean(jnp.square(pr_f32), axis=-1, keepdims=True) + 1e-12)
        r_t = jax.lax.stop_gradient(
            jnp.sqrt(jnp.maximum(e_true[..., None], 0.0) + 1e-12)
        )
        sq_err = jnp.mean(jnp.square(pr_f32 * (r_t / r_p) - targ_vec), axis=-1)
        safe_sq = jnp.where(valid_mask, sq_err, 0.0)
        tok_loss = float(alpha) * jnp.log1p(safe_sq / float(alpha))
        w_loss_sum = jnp.sum(tok_w * tok_loss)
        w_sum = jnp.sum(tok_w)
        ov_sum = jnp.sum(valid_mask.astype(jnp.float32))
        return w_loss_sum, w_sum, ov_sum

    step = int(batch_chunk_size) if int(batch_chunk_size) > 0 else B
    if 0 < step < B:
        n_chunks = -(-B // step)
        B_pad = n_chunks * step
        pad = B_pad - B
        pg_p = jnp.pad(patch_g, ((0, pad), (0, 0), (0, 0), (0, 0)))
        pl_p = jnp.pad(patch_l, ((0, pad), (0, 0), (0, 0), (0, 0)))
        pr_p = (
            jnp.pad(pred_l, ((0, pad), (0, 0), (0, 0), (0, 0))).reshape(
                n_chunks, step, L, T_L, D
            )
            if pred_l is not None
            else None
        )
        bg_p = jnp.pad(boxes_g, ((0, pad), (0, 0), (0, 0)))
        bl_p = jnp.pad(boxes_l, ((0, pad), (0, 0), (0, 0)))
        vb_p = (jnp.arange(B_pad) < B).reshape(n_chunks, step)

        xs = (
            pg_p.reshape(n_chunks, step, G, patch_g.shape[2], D),
            pl_p.reshape(n_chunks, step, L, T_L, D),
            pr_p,
            bg_p.reshape(n_chunks, step, G, 5),
            bl_p.reshape(n_chunks, step, L, 5),
            vb_p,
        )

        def _scan_body(carry, item):
            wl_acc, w_acc, ov_acc = carry
            pg_c, pl_c, pr_c_opt, bg_c, bl_c, vb_c = item
            dwl, dw, dov = jax.checkpoint(_chunk_terms)(
                pg_c, pl_c, pr_c_opt, bg_c, bl_c, vb_c
            )
            return (wl_acc + dwl, w_acc + dw, ov_acc + dov), None

        z0 = jnp.zeros((), dtype=jnp.float32)
        (wl_tot, w_tot, ov_tot), _ = jax.lax.scan(_scan_body, (z0, z0, z0), xs)
    else:
        wl_tot, w_tot, ov_tot = _chunk_terms(
            patch_g,
            patch_l,
            pred_l,
            boxes_g,
            boxes_l,
            jnp.ones((B,), dtype=bool),
        )

    denom_tokens = float(B * L * T_L)
    w_mean_local = w_tot / denom_tokens
    ov_frac_local = ov_tot / denom_tokens
    wl_mean_local = wl_tot / denom_tokens

    if pmap_axis_name is not None:
        w_denom = jax.lax.pmean(w_mean_local, axis_name=pmap_axis_name)
        ov_denom = jax.lax.pmean(ov_frac_local, axis_name=pmap_axis_name)
    else:
        w_denom = w_mean_local
        ov_denom = ov_frac_local

    r_scale = jnp.clip(jnp.asarray(roi_scale, dtype=jnp.float32), 0.0, 1.0)
    eff_denom = jnp.maximum(w_denom, 0.15 * ov_denom)
    roi_loss_raw = jnp.where(
        (ov_denom > 1e-12) & (w_denom > 1e-12),
        wl_mean_local / jnp.maximum(eff_denom, 1e-12),
        0.0,
    )
    roi_loss = r_scale * roi_loss_raw
    metrics = {
        "roi_loss": roi_loss,
        "roi_overlap_frac": jax.lax.stop_gradient(ov_frac_local),
        "roi_weight_mean": jax.lax.stop_gradient(w_mean_local),
    }
    return roi_loss, metrics
