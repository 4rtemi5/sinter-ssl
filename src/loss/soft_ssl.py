# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Spatial grain sintering objective (L_spatial) in unnormalized flat Euclidean space."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp

from src.centroid_posterior import planetary_centroid
from src.loss.certainty import _view_certainty_stats
from src.loss.distill_scan import _chunked_centroid_distillation, _full_distillation


@dataclass(frozen=True)
class SoftSslLossOptions:
    """Static configuration for Sinter-SSL spatial, [CLS], and tangent RoI objectives."""

    pos_scale: float = -1.0
    pos_scale_mode: str = "inv_m"  # "inv_m" | "legacy" | "inv_m_view" | "m2_matched"
    center_loss_weight: float = 1.0
    spike_guard_factor: float = 3.0
    encoder_seq_chunk: int = 0
    loss_chunk_size: int = 0
    multi_crop: bool = True
    n_global_crops: int = 4
    n_local_crops: int = 20
    local_crop_size: int = 96
    crop_area_weighting: bool = True
    vit_patch_size: int = 16
    mag_gate_mode: str = "maxent_half"  # "maxent_half" | "legacy" | "maxent" | "none"
    mag_gate_z0: float = 0.05
    mag_gate_width: float = 0.25
    mag_gate_cmax: float = 0.5
    ssl_bce_mode: str = "barron"
    probe_ce_mode: str = "barron"
    # Directional [CLS] LOO branch
    use_cls_token: bool = True
    cls_loss_weight: float = 0.05
    cls_sharp_temp: float = 0.25
    cls_use_local_temp: bool = True
    cls_repel_shield: bool = True
    cls_repel_gamma: float = 2.0
    cls_repel_quantile_cap: float = 0.10
    cls_area_weight_pos: bool = True
    cls_center_loss_weight: float = 1.0
    cls_loo_pos: bool = True
    # Zero-radial-force tangent RoI correspondence
    roi_align_weight: float = 0.02
    ws_self_attention: bool = True


def _compute_auto_pos_scale(
    mode: str,
    M: int,
    w_certainty: jax.Array,
    w_weight: jax.Array,
    w_sample_certainty: jax.Array,
) -> jax.Array:
    if mode == "legacy":
        return (1.0 / M) * w_weight * w_sample_certainty
    if mode == "inv_m":
        return (1.0 / M) * w_sample_certainty
    if mode == "inv_m_view":
        return w_weight * w_sample_certainty
    if mode == "m2_matched":
        return 0.25 * w_certainty
    raise ValueError(
        f"pos_scale_mode must be 'legacy' | 'inv_m' | 'inv_m_view' | 'm2_matched', got {mode!r}."
    )


def compute_soft_ssl_loss(
    embeddings: jax.Array,
    *,
    options: SoftSslLossOptions | None = None,
    view_area: jax.Array | None = None,
) -> tuple[jax.Array, dict]:
    """Compute Sinter-SSL spatial grain sintering loss ``L_spatial = L_distill + L_center``."""
    opts = options if options is not None else SoftSslLossOptions()

    if opts.mag_gate_mode not in ("legacy", "maxent", "maxent_half", "none"):
        raise ValueError(
            f"mag_gate_mode must be legacy|maxent|maxent_half|none, got {opts.mag_gate_mode!r}."
        )
    if opts.mag_gate_mode in ("maxent", "maxent_half"):
        if opts.mag_gate_z0 <= 0.0:
            raise ValueError(
                f"mag_gate_z0 must be > 0 for mag_gate_mode={opts.mag_gate_mode!r}."
            )
        if opts.mag_gate_width <= 0.0:
            raise ValueError(
                f"mag_gate_width must be > 0 for mag_gate_mode={opts.mag_gate_mode!r}."
            )
    if opts.mag_gate_mode == "maxent_half" and not (0.0 < opts.mag_gate_cmax <= 1.0):
        raise ValueError(
            f"mag_gate_cmax must be in (0, 1] for mag_gate_mode='maxent_half', got {opts.mag_gate_cmax}."
        )
    if opts.pos_scale_mode not in ("legacy", "inv_m", "inv_m_view", "m2_matched"):
        raise ValueError(
            f"pos_scale_mode must be legacy|inv_m|inv_m_view|m2_matched, got {opts.pos_scale_mode!r}."
        )

    N, M, d = embeddings.shape
    embeddings = embeddings.astype(jnp.float32)
    student_emb_sq = jnp.mean(jnp.square(embeddings), axis=-1, keepdims=True)
    eff_view_area = view_area if opts.crop_area_weighting else None

    (
        view_certainty,
        view_uncertainty,
        view_weight,
        sample_certainty,
        view_noise,
        view_temperature,
        c_mag,
        snr_reliability,
    ) = _view_certainty_stats(
        embeddings,
        opts.mag_gate_mode,
        opts.mag_gate_z0,
        opts.mag_gate_width,
        opts.mag_gate_cmax,
        0,
        eff_view_area,
    )

    use_auto_scale = opts.pos_scale < 0.0
    legacy_auto_scale = use_auto_scale and opts.pos_scale_mode == "legacy"

    # Live uncertainty-shrunk instance barycenters (no stop_gradient -> action-reaction coalescence)
    mu_planetary = planetary_centroid(
        embeddings, view_certainty, view_area=eff_view_area
    )
    K = N
    mask_1d = jnp.eye(N, K, dtype=bool).reshape(N, 1, K)
    if M > 1:
        if use_auto_scale:
            scale_factor = _compute_auto_pos_scale(
                opts.pos_scale_mode,
                M,
                view_certainty,
                view_weight,
                sample_certainty,
            )
        else:
            scale_factor = opts.pos_scale
    else:
        scale_factor = 0.0

    chunk_K = int(opts.loss_chunk_size)
    if chunk_K > 0:
        (
            distillation_loss,
            uncertainty_w,
            d_eff,
            threshold,
            dynamic_temp,
            calib_raw,
        ) = _chunked_centroid_distillation(
            embeddings,
            student_emb_sq,
            mu_planetary,
            mask_1d,
            scale_factor,
            view_certainty,
            view_uncertainty,
            legacy_auto_scale,
            N,
            M,
            K,
            d,
            chunk_K,
            opts.ssl_bce_mode,
        )
    else:
        (
            distillation_loss,
            uncertainty_w,
            d_eff,
            threshold,
            dynamic_temp,
            calib_raw,
        ) = _full_distillation(
            embeddings,
            student_emb_sq,
            mu_planetary,
            mask_1d,
            scale_factor,
            view_certainty,
            view_uncertainty,
            legacy_auto_scale,
            N,
            M,
            K,
            d,
            opts.ssl_bce_mode,
        )

    T_m = jax.lax.stop_gradient(view_noise + 1e-8)
    center_loss = jnp.mean(uncertainty_w * jnp.log1p(student_emb_sq / (1.0 + T_m)))

    total_loss = distillation_loss + opts.center_loss_weight * center_loss

    metrics = {
        "loss_total": total_loss,
        "loss_distill": distillation_loss,
        "loss_center": center_loss,
        "d_eff": jnp.mean(d_eff),
        "temp_mean": jnp.mean(dynamic_temp),
        "thresh_mean": jnp.mean(threshold),
        "certainty_mean": jnp.mean(view_certainty),
        "uncertainty_mean": jnp.mean(view_uncertainty),
        "snr_mean": jnp.mean(snr_reliability),
        "c_mag_mean": jnp.mean(c_mag),
        "view_temperature": jnp.mean(jnp.asarray(view_temperature)),
        "calib_batch_mu": calib_raw["batch_mu"],
        "calib_neg_mu": calib_raw["neg_mu"],
        "calib_pooled_var": calib_raw["pooled_var_mean"],
        "calib_global_mu_fg": calib_raw["global_mu_fg_mean"],
    }
    if eff_view_area is not None:
        metrics["crop_area_mean"] = jnp.mean(
            jnp.asarray(eff_view_area, dtype=jnp.float32)
        )
    return total_loss, metrics
