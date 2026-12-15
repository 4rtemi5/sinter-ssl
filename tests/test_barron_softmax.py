# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Tests for collapse-free Barron softmax / log_softmax / cross-entropy / BCE (arXiv:2610.31642)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.barron_softmax import (
    barron_cross_entropy,
    barron_dot_product_attention,
    barron_log_softmax,
    barron_softmax,
)
from src.loss.certainty import log_bce


def test_barron_log_softmax_matches_fp64_reference():
    rng = np.random.default_rng(0)
    z = rng.normal(0.0, 2.0, size=(8, 16)).astype(np.float32)
    z64 = z.astype(np.float64)
    ref = z64 - np.log(np.sum(np.exp(z64 - z64.max(axis=-1, keepdims=True)), axis=-1, keepdims=True)) - z64.max(axis=-1, keepdims=True)
    got = np.asarray(barron_log_softmax(jnp.asarray(z), axis=-1), dtype=np.float64)
    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=1e-5)


def test_barron_avoids_bf16_and_fp32_softmax_collapse():
    # Margin = 20 exceeds both bfloat16 c_16 (~5.55) and float32 c_32 (~16.64).
    z_f32 = jnp.array([[20.0, 0.0, -5.0]], dtype=jnp.float32)
    z_bf16 = z_f32.astype(jnp.bfloat16)

    # Standard float32 log_softmax collapses top entry to exact 0.0 at margin=20.
    assert float(jnp.max(jax.nn.log_softmax(z_f32, axis=-1))) == 0.0

    # Barron log_softmax stays strictly negative with exact non-zero gradient.
    ls_bar = barron_log_softmax(z_f32, axis=-1)
    assert float(jnp.max(ls_bar)) < 0.0
    np.testing.assert_allclose(float(ls_bar[0, 0]), -np.exp(-20.0), rtol=1e-2)

    # Native bfloat16 Barron log_softmax also remains strictly non-collapsed past c_16.
    z_m8 = jnp.array([[8.0, 0.0]], dtype=jnp.bfloat16)
    assert float(jnp.max(jax.nn.log_softmax(z_m8, axis=-1))) == 0.0
    assert float(jnp.max(barron_log_softmax(z_m8, axis=-1, upcast_low_precision=False))) < 0.0

    # Cross-entropy gradient with respect to logits is finite and non-zero at margin=20.
    grad_fn = jax.grad(lambda z: barron_cross_entropy(z, jnp.array([0]))[0])
    g = np.asarray(grad_fn(z_f32))
    assert np.all(np.isfinite(g))
    assert g[0, 0] < 0.0 and g[0, 1] > 0.0
    assert np.all(np.isfinite(np.asarray(barron_softmax(z_bf16, axis=-1))))


def test_barron_bce_with_log_probs_is_exact_and_stable():
    log_p = jnp.array([-1e-7, -0.5, -5.0, -30.0], dtype=jnp.float32)
    targets = jnp.array([0.0, 0.5, 1.0, 0.2], dtype=jnp.float32)
    loss = log_bce(log_p, targets, mode="barron")
    assert jnp.all(jnp.isfinite(loss))

    # Verify exact analytical value for moderate log_p = -0.5
    p = np.exp(-0.5)
    expected = -(0.5 * (-0.5) + 0.5 * np.log(1.0 - p))
    np.testing.assert_allclose(float(loss[1]), expected, atol=1e-6)

    # Gradients remain finite even right at log_p = -1e-7
    g = jax.grad(lambda lp: jnp.sum(log_bce(lp, targets, mode="barron")))(log_p)
    assert jnp.all(jnp.isfinite(g))


def test_barron_dot_product_attention_respects_mask():
    rng = np.random.default_rng(7)
    q = jnp.asarray(rng.normal(size=(2, 5, 3, 8)), dtype=jnp.float32)
    k = jnp.asarray(rng.normal(size=(2, 5, 3, 8)), dtype=jnp.float32)
    v = jnp.asarray(rng.normal(size=(2, 5, 3, 8)), dtype=jnp.float32)

    # Mask out key 0 for queries 1..4 (exact Sinter-SSL directional mask pattern)
    mask = jnp.ones((1, 1, 5, 5), dtype=bool).at[:, :, 1:, 0].set(False)
    out1 = barron_dot_product_attention(q, k, v, mask=mask, deterministic=True)
    v_mut = v.at[:, 0, :, :].set(1234.0)
    k_mut = k.at[:, 0, :, :].set(-999.0)
    out2 = barron_dot_product_attention(q, k_mut, v_mut, mask=mask, deterministic=True)

    # Queries 1..4 must be bit-identical despite huge perturbation to token 0
    np.testing.assert_array_equal(np.asarray(out1[:, 1:]), np.asarray(out2[:, 1:]))
    # Query 0 must change
    assert not np.allclose(np.asarray(out1[:, 0]), np.asarray(out2[:, 0]))
