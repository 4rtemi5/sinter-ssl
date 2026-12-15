# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Full-materialization and K-chunked scan star-graph distillation engines."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from src.loss.calibration import _teacher_probs_from_dist, resolve_calibration_stats
from src.loss.certainty import _pairwise_dist_matrix, log_bce


def _chunked_centroid_distillation(
    embeddings: jax.Array,
    emb_sq: jax.Array,
    mu_planetary: jax.Array,
    mask_1d: jax.Array,
    scale_factor: jax.Array | float,
    view_certainty: jax.Array,
    view_uncertainty: jax.Array,
    legacy_auto_scale: bool,
    N: int,
    M: int,
    K: int,
    d: int,
    chunk_K: int,
    ssl_bce_mode: str = "barron",
):
    """K-chunked star-graph distillation (``loss_chunk_size > 0``).

    Tiles the ``K`` instance barycenters into rematerialized ``jax.lax.scan`` chunks
    so peak pairwise memory scales as ``O(N * M * chunk_K)`` instead of ``O(N * M * K)``.
    """
    n_chunks = -(-K // chunk_K)
    K_pad = n_chunks * chunk_K
    pad = K_pad - K

    valid_chunks = (jnp.arange(K_pad) < K).reshape(n_chunks, chunk_K)
    if pad > 0:
        mu_p = jnp.pad(mu_planetary, ((0, pad), (0, 0)))
        mask_p = jnp.pad(mask_1d, ((0, 0), (0, 0), (0, pad)))
    else:
        mu_p, mask_p = mu_planetary, mask_1d
    mu_chunks = mu_p.reshape(n_chunks, chunk_K, d)
    mask_chunks = mask_p.reshape(N, 1, n_chunks, chunk_K).transpose(2, 0, 1, 3)

    mu_sq_full = jnp.mean(jnp.square(mu_p), axis=-1)
    mu_sq_chunks = mu_sq_full.reshape(n_chunks, chunk_K)

    diag_calib = (not legacy_auto_scale) and (K == N)
    if diag_calib:
        cross_diag = jnp.einsum("nmd,nd->nm", embeddings, mu_planetary[:N]) / d
        raw_diag = jnp.clip(
            emb_sq[..., 0] - 2.0 * cross_diag + mu_sq_full[:N].reshape(N)[:, None],
            min=0.0,
        )[..., None]
        pos_D_init = raw_diag * (1.0 / (M * M)) * view_certainty
    else:
        pos_D_init = jnp.zeros((N, M, 1), jnp.float32)

    def _pass_a(carry, xs):
        neg_mass, neg_sum, pos_D = carry
        mu_c, mask_c, mu_sq_c, _val_c = xs
        mask_c = jnp.broadcast_to(mask_c, (N, M, chunk_K))
        dist_c = _pairwise_dist_matrix(
            embeddings, emb_sq, mu_c, d, scale_factor, mask_c
        )
        c_teacher_c = mu_sq_c.reshape(1, 1, chunk_K) / (
            1.0 + mu_sq_c.reshape(1, 1, chunk_K)
        )
        pair_certainty_c = view_certainty * c_teacher_c
        neg_cond = ~mask_c
        neg_mass = neg_mass + jax.lax.stop_gradient(
            jnp.sum(jnp.where(neg_cond, pair_certainty_c, 0.0))
        )
        neg_sum = neg_sum + jax.lax.stop_gradient(
            jnp.sum(jnp.where(neg_cond, dist_c * pair_certainty_c, 0.0))
        )
        if not diag_calib:
            pos_D = pos_D + jax.lax.stop_gradient(
                jnp.sum(jnp.where(mask_c, dist_c, 0.0), axis=2, keepdims=True)
            )
        return (neg_mass, neg_sum, pos_D), None

    carry0 = (
        jnp.zeros((), jnp.float32),
        jnp.zeros((), jnp.float32),
        pos_D_init,
    )
    (neg_mass, neg_sum, pos_D), _ = jax.lax.scan(
        _pass_a, carry0, (mu_chunks, mask_chunks, mu_sq_chunks, valid_chunks)
    )

    pos_D = jax.lax.stop_gradient(pos_D)
    neg_mass = jnp.clip(neg_mass, min=1e-8)
    neg_mu_raw = jax.lax.stop_gradient(neg_sum / neg_mass)

    batch_mu_raw = jnp.mean(pos_D)
    if M > 2:
        pooled_var_raw = jnp.var(pos_D, axis=1, keepdims=True)
    else:
        pooled_var_raw = jnp.var(pos_D)
    global_mu_fg_raw = jnp.abs(jnp.mean(pos_D, axis=1, keepdims=True))
    calib_raw = {
        "batch_mu": jax.lax.stop_gradient(batch_mu_raw),
        "neg_mu": neg_mu_raw,
        "pooled_var_mean": jax.lax.stop_gradient(jnp.mean(pooled_var_raw)),
        "global_mu_fg_mean": jax.lax.stop_gradient(jnp.mean(global_mu_fg_raw)),
    }

    d_eff, threshold, dynamic_temp = resolve_calibration_stats(
        batch_mu_raw,
        neg_mu_raw,
        pooled_var_raw,
        global_mu_fg_raw,
        d,
        legacy_var_floor=(ssl_bce_mode == "legacy"),
    )
    threshold = jax.lax.stop_gradient(threshold)
    dynamic_temp = jax.lax.stop_gradient(dynamic_temp)

    u_denom = jnp.mean(view_uncertainty) + 1e-8
    uncertainty_w = jax.lax.stop_gradient(view_uncertainty / u_denom)

    def _pass_b(bce_sum, xs):
        mu_c, mask_c, valid_c = xs

        def _loss_chunk(mu_c, mask_c):
            mask_b = jnp.broadcast_to(mask_c, (N, M, chunk_K))
            val_3d = valid_c.reshape(1, 1, chunk_K)
            dist_c = _pairwise_dist_matrix(
                embeddings, emb_sq, mu_c, d, scale_factor, mask_b
            )
            teacher_c = _teacher_probs_from_dist(
                dist_c, mask_b, threshold, dynamic_temp
            )
            teacher_c = jax.lax.stop_gradient(teacher_c)
            student_lp = -0.9 * jnp.log1p(dist_c / 0.9)
            bce = log_bce(student_lp, teacher_c, mode=ssl_bce_mode) * uncertainty_w
            return jnp.sum(bce * val_3d)

        return bce_sum + jax.checkpoint(_loss_chunk)(mu_c, mask_c), None

    bce_sum, _ = jax.lax.scan(
        _pass_b,
        jnp.zeros((), jnp.float32),
        (mu_chunks, mask_chunks, valid_chunks),
    )
    distillation_loss = bce_sum / float(N * M * K)
    return (
        distillation_loss,
        uncertainty_w,
        d_eff,
        threshold,
        dynamic_temp,
        calib_raw,
    )


def _full_distillation(
    embeddings: jax.Array,
    emb_sq: jax.Array,
    mu_planetary: jax.Array,
    mask_1d: jax.Array,
    scale_factor: jax.Array | float,
    view_certainty: jax.Array,
    view_uncertainty: jax.Array,
    legacy_auto_scale: bool,
    N: int,
    M: int,
    K: int,
    d: int,
    ssl_bce_mode: str = "barron",
):
    """Full-materialization star-graph distillation (``loss_chunk_size == 0``)."""
    mask_3d = jnp.broadcast_to(mask_1d, (N, M, K))
    dist_matrix = _pairwise_dist_matrix(
        embeddings, emb_sq, mu_planetary, d, scale_factor, mask_3d
    )

    mu_sq = jnp.mean(jnp.square(mu_planetary), axis=-1).reshape(1, 1, K)
    c_teacher = mu_sq / (1.0 + mu_sq)
    pair_certainty = view_certainty * c_teacher

    if (not legacy_auto_scale) and (K == N):
        cross_diag = jnp.einsum("nmd,nd->nm", embeddings, mu_planetary[:N]) / d
        raw_diag = jnp.clip(
            emb_sq[..., 0] - 2.0 * cross_diag + mu_sq.reshape(K)[:N][:, None],
            min=0.0,
        )[..., None]
        pos_D = raw_diag * (1.0 / (M * M)) * view_certainty
    else:
        pos_D = jnp.sum(jnp.where(mask_3d, dist_matrix, 0.0), axis=2, keepdims=True)
    batch_mu_raw = jnp.mean(pos_D)

    if M > 2:
        pooled_var_raw = jnp.var(pos_D, axis=1, keepdims=True)
    else:
        pooled_var_raw = jnp.var(pos_D)

    neg_cond = ~mask_3d
    neg_mass = jnp.clip(jnp.sum(jnp.where(neg_cond, pair_certainty, 0.0)), min=1e-8)
    neg_mu_raw = (
        jnp.sum(jnp.where(neg_cond, dist_matrix * pair_certainty, 0.0)) / neg_mass
    )
    global_mu_fg_raw = jnp.abs(jnp.mean(pos_D, axis=1, keepdims=True))
    calib_raw = {
        "batch_mu": jax.lax.stop_gradient(batch_mu_raw),
        "neg_mu": jax.lax.stop_gradient(neg_mu_raw),
        "pooled_var_mean": jax.lax.stop_gradient(jnp.mean(pooled_var_raw)),
        "global_mu_fg_mean": jax.lax.stop_gradient(jnp.mean(global_mu_fg_raw)),
    }

    d_eff, threshold, dynamic_temp = resolve_calibration_stats(
        batch_mu_raw,
        neg_mu_raw,
        pooled_var_raw,
        global_mu_fg_raw,
        d,
        legacy_var_floor=(ssl_bce_mode == "legacy"),
    )

    teacher_probs = _teacher_probs_from_dist(
        dist_matrix, mask_3d, threshold, dynamic_temp
    )
    teacher_probs = jax.lax.stop_gradient(teacher_probs)

    alpha = 0.9
    student_log_probs = -alpha * jnp.log1p(dist_matrix / alpha)

    u_denom = jnp.mean(view_uncertainty) + 1e-8
    uncertainty_w = jax.lax.stop_gradient(view_uncertainty / u_denom)

    bce = log_bce(student_log_probs, teacher_probs, mode=ssl_bce_mode) * uncertainty_w
    distillation_loss = jnp.mean(bce)

    return (
        distillation_loss,
        uncertainty_w,
        d_eff,
        threshold,
        dynamic_temp,
        calib_raw,
    )
