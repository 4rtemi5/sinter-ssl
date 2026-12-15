# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Equilibrium calibration targets and zero-SVD effective dimensionality telemetry."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _teacher_probs_from_dist(
    dist_matrix: jax.Array,
    mask_3d: jax.Array,
    threshold: jax.Array,
    dynamic_temp: jax.Array,
) -> jax.Array:
    """Compute moment-matched chi-squared target probabilities with forced 1.0 positives.

    At equilibrium (Appendix A.1), ``dynamic_temp`` pins at ``1e-4`` while negative
    distances sit around ``1.2–3.6 >> threshold``, so off-diagonal entries underflow
    to exact ``0.0`` (bit-identical to ``I[k == n]``).
    """
    teacher_logits = -dist_matrix
    probs = jax.nn.sigmoid((teacher_logits + threshold) / dynamic_temp)
    return jnp.where(mask_3d, 1.0, probs)


def resolve_calibration_stats(
    batch_mu_raw: jax.Array,
    neg_mu_raw: jax.Array,
    pooled_var_raw: jax.Array,
    global_mu_fg_raw: jax.Array,
    d: int,
    legacy_var_floor: bool = False,
):
    """Compute scale-invariant ``(d_eff, threshold, dynamic_temp)`` from batch distances."""
    var_floor = 1e-8 if legacy_var_floor else (1e-8 * jnp.square(batch_mu_raw) + 1e-30)
    pooled_var = pooled_var_raw + var_floor

    d_eff = jnp.clip(2.0 * jnp.square(batch_mu_raw) / pooled_var, min=1.0, max=d)
    ideal_threshold = jnp.sqrt(2.0) * batch_mu_raw
    threshold = jnp.minimum(ideal_threshold, 0.8 * neg_mu_raw)
    dynamic_temp = jnp.clip(1.41421 * (global_mu_fg_raw / jnp.sqrt(d_eff)), min=1e-4)
    return d_eff, threshold, dynamic_temp
