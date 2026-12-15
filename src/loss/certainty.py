# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Per-view certainty statistics and distance/BCE primitives for Euclidean SSL."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def get_sq_dist(x: jax.Array, y: jax.Array) -> jax.Array:
    x_sq = jnp.sum(x**2, axis=-1, keepdims=True)
    y_sq = jnp.sum(y**2, axis=-1, keepdims=True)
    return -2 * jnp.dot(x, y.T) + x_sq + y_sq.T


def log1mexp(x: jax.Array) -> jax.Array:
    return jnp.where(
        x < jnp.log(0.5),
        jnp.log1p(-jnp.exp(x)),
        jnp.log(-jnp.expm1(x)),
    )


def log_bce(log_x: jax.Array, y: jax.Array, mode: str = "barron") -> jax.Array:
    """Binary cross-entropy in log-probability space.

    Modes:
    - ``"barron"`` (default; Barron 2610.31642 binary analogue): evaluates the
      positive branch ``-y * log_x`` without upper clipping so positive pairs with
      ``0 < student_dist < 1e-7`` retain exact non-zero contraction gradients,
      while masking out ``log1mexp`` cleanly when ``y >= 1.0``.
    - ``"legacy"`` (bit-exact with historical pre-Barron runs): clips ``log_x`` at
      ``max=-1e-7`` to avoid ``0 * log1mexp(0) = NaN`` when ``y == 1``.
    """
    if mode == "legacy":
        safe_log_x = jnp.clip(log_x, max=-1e-7)
        return -(y * safe_log_x + (1.0 - y) * log1mexp(safe_log_x))
    if mode == "barron":
        eps = jnp.finfo(jnp.float32).eps
        safe_for_1m = jnp.minimum(log_x, -eps)
        neg_term = jnp.where(y >= 1.0, 0.0, (1.0 - y) * log1mexp(safe_for_1m))
        pos_term = jnp.where(y <= 0.0, 0.0, y * log_x)
        return -(pos_term + neg_term)
    raise ValueError(f"ssl_bce_mode must be 'legacy' or 'barron', got {mode!r}.")


def _pairwise_dist_matrix(
    embeddings: jax.Array,
    emb_sq: jax.Array,
    mu_j: jax.Array,
    d: int,
    scale_factor: jax.Array | float,
    mask_3d: jax.Array,
) -> jax.Array:
    """Mean-square distances between views and centroids, with soft positives."""
    mu_sq = jnp.mean(jnp.square(mu_j), axis=-1).reshape(1, 1, mu_j.shape[0])
    emb_mu_cross = jnp.matmul(embeddings, mu_j.T) / d
    dist_sq = jnp.clip(emb_sq - 2.0 * emb_mu_cross + mu_sq, min=0.0)
    return jnp.where(mask_3d, dist_sq * scale_factor, dist_sq)


def _view_certainty_stats(
    x: jax.Array,
    mag_gate_mode: str = "legacy",
    mag_gate_z0: float = 0.05,
    mag_gate_width: float = 0.25,
    mag_gate_cmax: float = 0.5,
    anchor_views: int = 0,
    view_area: jax.Array | None = None,
):
    """Per-view magnitude-certainty & cross-view SNR statistics of an (N, M, d) cloud.

    Bit-exact with historical runs when ``mag_gate_mode="legacy"``,
    ``anchor_views=0``, and ``view_area=None``.

    Args:
        x: Cloud tensor of shape ``(N, M, d)``.
        mag_gate_mode:
            - ``"legacy"``: ``z / (1 + z)``
            - ``"maxent"``: ``sigmoid((log z - log z0) / width)`` (saturates at 1.0)
            - ``"maxent_half"``: ``cmax * sigmoid((log z - log z0) / width)``
              (zero loop gain at ``z ~ 1`` while preserving ``u_m >= 1 - cmax = 0.5``)
            - ``"none"``: ``1.0``
        mag_gate_z0: Dead-stream floor transition energy ``z0``.
        mag_gate_width: Log-space gate transition width.
        mag_gate_cmax: Upper asymptote for ``"maxent_half"`` (default ``0.5``).
        anchor_views: If ``0 < anchor_views < M``, estimate first-pass signal
            mean ``view_mean`` exclusively from ``x[:, :anchor_views, :]`` (e.g.
            global views in multi-crop) while measuring ``view_noise`` for all ``M``
            views relative to that global mean.
        view_area: Optional realized crop area fractions of shape ``(N, M)`` or
            ``(N, M, 1)``. When provided, weights the Pass-1 signal mean
            ``view_mean``, MAP barycentric ``view_weight``, and ``sample_certainty``
            by normalized per-sample crop area ``alpha_{n,m} = a_{n,m} / sum_m a_{n,m}``
            while keeping per-view ``view_certainty`` in ``[0, cmax]`` and
            ``view_uncertainty`` in ``[1 - cmax, 1]``.
    """
    emb_sq = jnp.mean(jnp.square(x), axis=-1, keepdims=True)
    if mag_gate_mode == "legacy":
        c_mag = emb_sq / (1.0 + emb_sq)
    elif mag_gate_mode == "maxent":
        c_mag = jax.nn.sigmoid(
            (jnp.log(emb_sq) - jnp.log(mag_gate_z0)) / mag_gate_width
        )
    elif mag_gate_mode == "maxent_half":
        c_mag = mag_gate_cmax * jax.nn.sigmoid(
            (jnp.log(jnp.clip(emb_sq, min=1e-30)) - jnp.log(mag_gate_z0))
            / mag_gate_width
        )
    elif mag_gate_mode == "none":
        c_mag = jnp.ones_like(emb_sq)
    else:
        raise ValueError(
            f"mag_gate_mode must be legacy|maxent|maxent_half|none, got {mag_gate_mode!r}."
        )

    N, M = x.shape[0], x.shape[1]
    area_alpha = None
    if view_area is not None:
        a_raw = jnp.clip(
            jax.lax.stop_gradient(jnp.asarray(view_area, dtype=jnp.float32)),
            min=0.0,
        ).reshape(N, M, 1)
        a_sum = jnp.clip(jnp.sum(a_raw, axis=1, keepdims=True), min=1e-8)
        area_alpha = a_raw / a_sum

    if 0 < anchor_views < M:
        if area_alpha is not None:
            a_anc = area_alpha[:, :anchor_views, :]
            a_anc = a_anc / jnp.clip(jnp.sum(a_anc, axis=1, keepdims=True), min=1e-8)
            view_mean = jnp.sum(x[:, :anchor_views, :] * a_anc, axis=1, keepdims=True)
        else:
            view_mean = jnp.mean(x[:, :anchor_views, :], axis=1, keepdims=True)
    elif area_alpha is not None:
        view_mean = jnp.sum(x * area_alpha, axis=1, keepdims=True)
    else:
        view_mean = jnp.mean(x, axis=1, keepdims=True)
    signal = jnp.mean(jnp.square(view_mean), axis=-1, keepdims=True)
    view_noise = jnp.mean(jnp.square(x - view_mean), axis=-1, keepdims=True)
    snr_reliability = signal / (signal + view_noise + 1e-8)
    view_certainty = c_mag * snr_reliability
    view_uncertainty = 1.0 - view_certainty
    if area_alpha is not None:
        weighted_cert = area_alpha * view_certainty
        view_mass = jnp.clip(jnp.sum(weighted_cert, axis=1, keepdims=True), min=1e-8)
        view_weight = weighted_cert / view_mass
        sample_certainty = jnp.sum(weighted_cert, axis=1, keepdims=True)
    else:
        view_mass = jnp.clip(jnp.sum(view_certainty, axis=1, keepdims=True), min=1e-8)
        view_weight = view_certainty / view_mass
        sample_certainty = jnp.mean(view_certainty, axis=1, keepdims=True)
    view_temperature = jnp.mean(view_noise, axis=1) + 1e-8
    view_temperature = view_temperature.reshape(x.shape[0], 1)
    return (
        view_certainty,
        view_uncertainty,
        view_weight,
        sample_certainty,
        view_noise,
        view_temperature,
        c_mag,
        snr_reliability,
    )
