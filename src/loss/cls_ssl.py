# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Pairwise directional [CLS] Leave-One-Out global sintering loss with variance shield."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from src.barron_softmax import barron_softmax
from src.loss.certainty import _view_certainty_stats, log_bce


@dataclass(frozen=True)
class ClsSslLossOptions:
    """Configuration options for ``compute_cls_ssl_loss`` (Section 3.5.1)."""

    n_global_crops: int = 4
    sharp_temp: float = 0.25
    use_local_temp: bool = True
    repel_shield: bool = True
    repel_gamma: float = 2.0
    repel_quantile_cap: float = 0.10
    area_weight_pos: bool = True
    loo_pos: bool = True
    pos_weight: float = 1.0
    neg_weight: float = 1.0
    center_loss_weight: float = 1.0
    alpha: float = 0.9
    mag_gate_mode: str = "maxent_half"
    mag_gate_z0: float = 0.05
    mag_gate_width: float = 0.25
    mag_gate_cmax: float = 0.5
    ssl_bce_mode: str = "barron"
    crop_area_weighting: bool = True
    loss_chunk_size: int = 0


def _repulsion_chunked(
    cls_embeddings: jax.Array,
    emb_sq: jax.Array,
    mu_neg: jax.Array,
    w_repel_off: jax.Array,
    active_neg_mask: jax.Array,
    uncertainty_w: jax.Array,
    alpha: float,
    ssl_bce_mode: str,
    chunk_K: int,
) -> jax.Array:
    """K-chunked evaluation of pairwise [CLS] Student-t repulsion against global anchors."""
    N, M, d = cls_embeddings.shape
    K_tot = int(mu_neg.shape[0])
    n_chunks = -(-K_tot // chunk_K)
    K_pad = n_chunks * chunk_K
    pad = K_pad - K_tot
    if pad > 0:
        mu_p = jnp.pad(mu_neg, ((0, pad), (0, 0)))
        w_rep_p = jnp.pad(w_repel_off, ((0, 0), (0, pad)))
        act_p = jnp.pad(active_neg_mask, ((0, 0), (0, pad)), constant_values=False)
    else:
        mu_p, w_rep_p, act_p = mu_neg, w_repel_off, active_neg_mask

    mu_chunks = mu_p.reshape(n_chunks, chunk_K, d)
    w_rep_chunks = w_rep_p.reshape(N, n_chunks, chunk_K).transpose(1, 0, 2)
    act_chunks = act_p.reshape(N, n_chunks, chunk_K).transpose(1, 0, 2)
    valid_chunks = (jnp.arange(K_pad) < K_tot).reshape(n_chunks, chunk_K)

    def _scan_body(neg_sum, xs):
        mu_c, w_rep_c, act_c, valid_c = xs

        def _chunk_fn(cls_in, esq_in, mu_in, w_rep_in, act_in):
            mu_sq_in = jnp.mean(jnp.square(mu_in), axis=-1)
            cross_c = jnp.matmul(cls_in, mu_in.T) / float(d)
            dist_raw = jnp.clip(
                esq_in - 2.0 * cross_c + mu_sq_in.reshape(1, 1, chunk_K), min=0.0
            )
            act_3d = act_in[:, None, :] & valid_c.reshape(1, 1, chunk_K)
            dist_safe = jnp.where(act_3d, dist_raw, 1.0)
            student_lp_c = -alpha * jnp.log1p(dist_safe / alpha)
            neg_bce_c = log_bce(
                student_lp_c, jnp.zeros_like(student_lp_c), mode=ssl_bce_mode
            )
            neg_masked = jnp.where(act_3d, neg_bce_c, 0.0)
            return jnp.sum(
                neg_masked * w_rep_in[:, None, :] * uncertainty_w[:, :, None]
            )

        dn = jax.checkpoint(_chunk_fn)(cls_embeddings, emb_sq, mu_c, w_rep_c, act_c)
        return neg_sum + dn, None

    neg_total, _ = jax.lax.scan(
        _scan_body,
        jnp.zeros((), jnp.float32),
        (mu_chunks, w_rep_chunks, act_chunks, valid_chunks),
    )
    return neg_total / float(N * M * max(N - 1, 1))


def compute_cls_ssl_loss(
    cls_embeddings: jax.Array,
    *,
    options: ClsSslLossOptions | None = None,
    view_area: jax.Array | None = None,
) -> tuple[jax.Array, dict]:
    """Compute pairwise unnormalized [CLS] SSL loss ``L_CLS`` (Eq. 14).

    Global crops form certainty-sharpened stop-gradient anchors (with Leave-One-Out
    targets across global views), local crops align to the full global anchor under
    adaptive local-spread temperature ``1 + sg(V_loc)``, and off-diagonal repulsion
    is gated by a quantile-capped within-instance variance shield.
    """
    opts = options if options is not None else ClsSslLossOptions()
    if opts.sharp_temp <= 0.0:
        raise ValueError(f"sharp_temp must be > 0, got {opts.sharp_temp}.")
    if opts.alpha <= 0.0:
        raise ValueError(f"alpha must be > 0, got {opts.alpha}.")
    if opts.repel_gamma < 0.0:
        raise ValueError(f"repel_gamma must be >= 0, got {opts.repel_gamma}.")
    if not (0.0 < opts.repel_quantile_cap < 1.0):
        raise ValueError(
            f"repel_quantile_cap must be in (0, 1), got {opts.repel_quantile_cap}."
        )
    if cls_embeddings.ndim != 3:
        raise ValueError(
            f"cls_embeddings must have shape (N, M, d), got {cls_embeddings.shape}."
        )

    N, M, d = cls_embeddings.shape
    if N < 1 or M < 1 or d < 1:
        raise ValueError(
            f"cls_embeddings dimensions must be >= 1, got {(N, M, d)}."
        )

    cls_f32 = cls_embeddings.astype(jnp.float32)
    raw_area = (
        jnp.asarray(view_area, dtype=jnp.float32) if view_area is not None else None
    )
    eff_area = raw_area if opts.crop_area_weighting else None
    G = int(opts.n_global_crops) if 0 < int(opts.n_global_crops) < M else M

    (
        view_certainty,
        view_uncertainty,
        _view_weight,
        _sample_certainty,
        _view_noise,
        _view_temp,
        c_mag,
        snr_reliability,
    ) = _view_certainty_stats(
        cls_f32,
        mag_gate_mode=opts.mag_gate_mode,
        mag_gate_z0=opts.mag_gate_z0,
        mag_gate_width=opts.mag_gate_width,
        mag_gate_cmax=opts.mag_gate_cmax,
        anchor_views=G if G < M else 0,
        view_area=eff_area,
    )

    # 1. Sharpened certainty- & crop-area-weighted global [CLS] anchor (+ LOO targets)
    c_glob = cls_f32[:, :G, :]
    cert_glob = view_certainty[:, :G, 0]
    if eff_area is not None:
        a_glob_raw = jnp.clip(
            jax.lax.stop_gradient(eff_area.reshape(N, M)[:, :G]), min=1e-8
        )
        alpha_glob = a_glob_raw / jnp.clip(
            jnp.sum(a_glob_raw, axis=1, keepdims=True), min=1e-8
        )
    else:
        alpha_glob = jnp.full((N, G), 1.0 / float(G), dtype=jnp.float32)

    log_w_sharp = jnp.log(jnp.clip(alpha_glob, min=1e-12)) + (
        1.0 / float(opts.sharp_temp)
    ) * jnp.log(jnp.clip(cert_glob, min=1e-12))
    w_sharp = jax.nn.softmax(log_w_sharp, axis=1)
    mu_glob = jnp.sum(c_glob * w_sharp[:, :, None], axis=1)
    mu_target = jax.lax.stop_gradient(mu_glob)

    mu_glob_loo = None
    if opts.loo_pos and G >= 2:
        eye_G = jnp.eye(G, dtype=bool)
        logits_loo = jnp.where(eye_G[None, :, :], -jnp.inf, log_w_sharp[:, None, :])
        w_loo = barron_softmax(logits_loo, axis=-1, upcast_low_precision=False)
        mu_glob_loo = jax.lax.stop_gradient(jnp.einsum("ngk,nkd->ngd", w_loo, c_glob))

    # 2. Within-sample local [CLS] spread V_loc & floored student stiffness (1 + sg(V_loc))
    n_local = M - G
    if n_local >= 2:
        c_loc = cls_f32[:, G:, :]
        mean_loc = jnp.mean(c_loc, axis=1, keepdims=True)
        v_loc = jnp.mean(jnp.square(c_loc - mean_loc), axis=(1, 2))
    elif M >= 2:
        mean_all = jnp.mean(cls_f32, axis=1, keepdims=True)
        v_loc = jnp.mean(jnp.square(cls_f32 - mean_all), axis=(1, 2))
    else:
        v_loc = jnp.zeros((N,), dtype=jnp.float32)

    if opts.use_local_temp:
        student_temp = 1.0 + jax.lax.stop_gradient(v_loc)
    else:
        student_temp = jnp.ones((N,), dtype=jnp.float32)

    u_denom = jnp.mean(view_uncertainty) + 1e-8
    uncertainty_w = jax.lax.stop_gradient(view_uncertainty[..., 0] / u_denom)

    # 3. Positive LOO global & local->global alignment
    if mu_glob_loo is not None:
        if M > G:
            loc_targets = jnp.broadcast_to(mu_target[:, None, :], (N, M - G, d))
            pos_targets = jnp.concatenate([mu_glob_loo, loc_targets], axis=1)
        else:
            pos_targets = mu_glob_loo
        pos_dist = jnp.mean(jnp.square(cls_f32 - pos_targets), axis=-1)
    else:
        pos_dist = jnp.mean(jnp.square(cls_f32 - mu_target[:, None, :]), axis=-1)

    pos_per_view = opts.alpha * jnp.log1p(
        pos_dist / (opts.alpha * student_temp[:, None])
    )
    if opts.area_weight_pos and raw_area is not None:
        a_all_raw = jnp.clip(jax.lax.stop_gradient(raw_area.reshape(N, M)), min=1e-8)
        pos_w = (
            float(M)
            * a_all_raw
            / jnp.clip(jnp.sum(a_all_raw, axis=1, keepdims=True), min=1e-8)
        )
    else:
        pos_w = uncertainty_w
    loss_pos = jnp.mean(pos_w * pos_per_view)

    # 4. Unbiased global [CLS] variance V_glob & quantile-capped repulsion shield
    if G >= 2:
        mean_glob = jnp.sum(c_glob * alpha_glob[:, :, None], axis=1, keepdims=True)
        var_glob_biased = jnp.sum(
            alpha_glob * jnp.mean(jnp.square(c_glob - mean_glob), axis=-1), axis=1
        )
        bessel_denom = jnp.clip(1.0 - jnp.sum(jnp.square(alpha_glob), axis=1), min=1e-6)
        v_glob = var_glob_biased / bessel_denom
    else:
        v_glob = v_loc

    emb_sq = jnp.mean(jnp.square(cls_f32), axis=-1, keepdims=True)
    if N <= 1:
        loss_neg = jnp.zeros((), dtype=jnp.float32)
        tau_n = jnp.zeros((N,), dtype=jnp.float32)
        q_cap_n = jnp.zeros((N,), dtype=jnp.float32)
        repel_w_mean = jnp.ones((), dtype=jnp.float32)
    else:
        mu_sq = jnp.mean(jnp.square(mu_target), axis=-1)
        d_glob = jnp.clip(
            mu_sq[:, None]
            + mu_sq[None, :]
            - (2.0 / float(d)) * jnp.matmul(mu_target, mu_target.T),
            min=0.0,
        )
        eye_N = jnp.eye(N, dtype=bool)
        d_off_sorted = jnp.sort(jnp.where(eye_N, jnp.inf, d_glob), axis=-1)[:, : N - 1]
        q_cap_n = jnp.maximum(
            jnp.quantile(d_off_sorted, opts.repel_quantile_cap, axis=-1), 0.0
        )
        tau_n = jax.lax.stop_gradient(
            jnp.minimum(opts.repel_gamma * jax.lax.stop_gradient(v_glob), q_cap_n)
        )

        if opts.repel_shield:
            safe_tau = jnp.maximum(tau_n[:, None], 1e-12)
            w_repel = jnp.where(
                tau_n[:, None] > 1e-12, -jnp.expm1(-d_glob / safe_tau), 1.0
            )
            w_repel = jax.lax.stop_gradient(jnp.clip(w_repel, 0.0, 1.0))
        else:
            w_repel = jnp.ones((N, N), dtype=jnp.float32)
        w_repel_off = jnp.where(eye_N, 0.0, w_repel)
        repel_w_mean = jax.lax.stop_gradient(
            jnp.sum(w_repel_off) / float(N * (N - 1))
        )

        chunk_K = int(opts.loss_chunk_size)
        if 0 < chunk_K < N:
            loss_neg = _repulsion_chunked(
                cls_f32,
                emb_sq,
                mu_target,
                w_repel_off,
                ~eye_N,
                uncertainty_w,
                opts.alpha,
                opts.ssl_bce_mode,
                chunk_K,
            )
        else:
            cross = jnp.matmul(cls_f32, mu_target.T) / float(d)
            dist_nmk = jnp.clip(
                emb_sq - 2.0 * cross + mu_sq.reshape(1, 1, N), min=0.0
            )
            student_lp = -opts.alpha * jnp.log1p(dist_nmk / opts.alpha)
            neg_bce = log_bce(
                student_lp, jnp.zeros_like(student_lp), mode=opts.ssl_bce_mode
            )
            loss_neg = jnp.sum(
                neg_bce * w_repel_off[:, None, :] * uncertainty_w[:, :, None]
            ) / float(N * M * (N - 1))

    # 5. Adaptive radial origin barrier floored at 1.0
    cls_emb_sq = emb_sq[..., 0]
    loss_center = jnp.mean(
        uncertainty_w * jnp.log1p(cls_emb_sq / student_temp[:, None])
    )

    total_loss = (
        opts.pos_weight * loss_pos
        + opts.neg_weight * loss_neg
        + opts.center_loss_weight * loss_center
    )

    cls_norm = jax.lax.stop_gradient(
        jnp.mean(jnp.sqrt(jnp.maximum(float(d) * cls_emb_sq, 0.0)))
    )
    metrics = {
        "cls_loss_total": total_loss,
        "cls_loss_pos": loss_pos,
        "cls_loss_neg": loss_neg,
        "cls_loss_center": loss_center,
        "cls_v_loc_mean": jax.lax.stop_gradient(jnp.mean(v_loc)),
        "cls_v_glob_mean": jax.lax.stop_gradient(jnp.mean(v_glob)),
        "cls_tau_mean": jax.lax.stop_gradient(jnp.mean(tau_n)),
        "cls_qcap_mean": jax.lax.stop_gradient(jnp.mean(q_cap_n)),
        "cls_repel_w_mean": repel_w_mean,
        "cls_certainty_mean": jax.lax.stop_gradient(jnp.mean(view_certainty)),
        "cls_c_mag_mean": jax.lax.stop_gradient(jnp.mean(c_mag)),
        "cls_snr_mean": jax.lax.stop_gradient(jnp.mean(snr_reliability)),
        "cls_norm_mean": cls_norm,
        "cls_sharp_max_w": jax.lax.stop_gradient(jnp.mean(jnp.max(w_sharp, axis=1))),
    }
    return total_loss, metrics
