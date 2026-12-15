# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Uncertainty-shrunk live grain barycenters in flat Euclidean space (R^d)."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _normalize_view_area(
    view_area: jax.Array, n_samples: int, n_views: int
) -> jax.Array:
    a_raw = jnp.clip(
        jax.lax.stop_gradient(jnp.asarray(view_area, dtype=jnp.float32)),
        min=0.0,
    ).reshape(n_samples, n_views, 1)
    a_sum = jnp.clip(jnp.sum(a_raw, axis=1, keepdims=True), min=1e-8)
    return a_raw / a_sum


def centroid_map(
    views: jax.Array,
    view_certainty: jax.Array,
    view_area: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Certainty- and area-weighted MAP barycenter and normalized view weights.

    Args:
        views: ``(N, M, d)`` view embeddings.
        view_certainty: ``(N, M, 1)`` non-negative per-view certainty weights ``c_m``.
        view_area: Optional ``(N, M)`` or ``(N, M, 1)`` realized crop area fractions.

    Returns:
        ``(mu_map, weights, mass)`` where ``mu_map`` has shape ``(N, d)``,
        ``weights`` has shape ``(N, M, 1)`` with ``sum_m weights = 1``, and
        ``mass`` has shape ``(N, 1, 1)``.
    """
    views = views.astype(jnp.float32)
    c = view_certainty.astype(jnp.float32)
    if view_area is not None:
        alpha = _normalize_view_area(view_area, views.shape[0], views.shape[1])
        wc = alpha * c
        w_mass = jnp.clip(jnp.sum(wc, axis=1, keepdims=True), min=1e-8)
        weights = wc / w_mass
        mass = jnp.clip(views.shape[1] * w_mass, min=1e-8)
        mu_map = jnp.sum(views * weights, axis=1)
        return mu_map, weights, mass
    mass = jnp.clip(jnp.sum(c, axis=1, keepdims=True), min=1e-8)
    weights = c / mass
    mu_map = jnp.sum(views * weights, axis=1)
    return mu_map, weights, mass


def planetary_centroid(
    views: jax.Array,
    view_certainty: jax.Array,
    view_area: jax.Array | None = None,
) -> jax.Array:
    """Live uncertainty-shrunk instance barycenter: ``mu_n = c_bar_n * sum_m w_{n,m} x_{n,m}``."""
    mu_map, _weights, _mass = centroid_map(views, view_certainty, view_area=view_area)
    if view_area is not None:
        alpha = _normalize_view_area(view_area, views.shape[0], views.shape[1])
        sample_c = jnp.sum(alpha * view_certainty.astype(jnp.float32), axis=1)
    else:
        sample_c = jnp.mean(view_certainty, axis=1)
    return mu_map * sample_c
