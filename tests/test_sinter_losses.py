# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Unit tests for Sinter-SSL spatial sintering, directional [CLS] LOO, and tangent RoI losses."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.loss import (
    ClsSslLossOptions,
    SoftSslLossOptions,
    compute_cls_ssl_loss,
    compute_roi_patch_align_loss,
    compute_soft_ssl_loss,
)
from src.loss.certainty import _view_certainty_stats
from src.vit import ViT_Tiny


def test_maxent_half_gate_properties():
    # Construct (4, 1, 8) vectors whose mean-square energies z equal [1e-6, 0.05, 1.0, 1e4].
    zs = jnp.array([1e-6, 0.05, 1.0, 1e4], dtype=jnp.float32)
    x = jnp.sqrt(zs)[:, None, None] * jnp.ones((4, 1, 8), dtype=jnp.float32)
    _, _, _, _, _, _, c_mag, _ = _view_certainty_stats(
        x, mag_gate_mode="maxent_half", mag_gate_z0=0.05, mag_gate_width=0.25, mag_gate_cmax=0.5
    )
    c = np.asarray(c_mag[:, 0, 0])
    assert c[0] < 1e-4
    np.testing.assert_allclose(c[1], 0.25, atol=1e-5)  # half of cmax=0.5 at z == z0
    assert c[3] <= 0.5 + 1e-6
    np.testing.assert_allclose(c[3], 0.5, atol=1e-4)
    assert np.all(np.diff(c) >= 0.0)


def test_view_certainty_suppresses_origin_and_noisy_views():
    # Sample 0: tight cluster away from origin; Sample 1: near origin; Sample 2: high variance
    x = jnp.zeros((3, 4, 16), dtype=jnp.float32)
    x = x.at[0].set(1.0 + 0.01 * jax.random.normal(jax.random.PRNGKey(0), (4, 16)))
    x = x.at[1].set(1e-3 * jax.random.normal(jax.random.PRNGKey(1), (4, 16)))
    x = x.at[2].set(jax.random.normal(jax.random.PRNGKey(2), (4, 16)) * 5.0)
    c_view, _, _, _, _, _, _c_mag, snr = _view_certainty_stats(
        x, mag_gate_mode="maxent_half", mag_gate_cmax=0.5
    )
    assert float(jnp.mean(c_view[0])) > float(jnp.mean(c_view[1])) * 10.0
    assert float(jnp.mean(snr[0])) > float(jnp.mean(snr[2]))


def test_soft_ssl_chunked_matches_unchunked_value_and_grad():
    rng = np.random.default_rng(12)
    logits = jnp.asarray(rng.normal(0.0, 0.6, size=(8, 6, 32)), dtype=jnp.float32)
    areas = jnp.asarray(rng.uniform(0.1, 1.0, size=(8, 6)), dtype=jnp.float32)

    opts_full = SoftSslLossOptions(
        loss_chunk_size=0,
        crop_area_weighting=True,
        mag_gate_mode="maxent_half",
        mag_gate_cmax=0.5,
        pos_scale_mode="inv_m",
        ssl_bce_mode="barron",
    )
    opts_chunk = SoftSslLossOptions(
        loss_chunk_size=3,
        crop_area_weighting=True,
        mag_gate_mode="maxent_half",
        mag_gate_cmax=0.5,
        pos_scale_mode="inv_m",
        ssl_bce_mode="barron",
    )

    def _f_full(x):
        loss_val, _ = compute_soft_ssl_loss(x, options=opts_full, view_area=areas)
        return loss_val

    def _f_chunk(x):
        loss_val, _ = compute_soft_ssl_loss(x, options=opts_chunk, view_area=areas)
        return loss_val

    l_full, g_full = jax.value_and_grad(_f_full)(logits)
    l_chunk, g_chunk = jax.value_and_grad(_f_chunk)(logits)
    np.testing.assert_allclose(float(l_chunk), float(l_full), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_chunk), np.asarray(g_full), atol=1e-5, rtol=1e-5)


def test_cls_ssl_loo_chunked_matches_unchunked():
    rng = np.random.default_rng(34)
    logits = jnp.asarray(rng.normal(0.0, 0.7, size=(8, 8, 32)), dtype=jnp.float32)
    areas = jnp.asarray(rng.uniform(0.08, 1.0, size=(8, 8)), dtype=jnp.float32)

    opts_full = ClsSslLossOptions(n_global_crops=4, loo_pos=True, loss_chunk_size=0)
    opts_chunk = ClsSslLossOptions(n_global_crops=4, loo_pos=True, loss_chunk_size=3)

    l_full, g_full = jax.value_and_grad(
        lambda x: compute_cls_ssl_loss(x, options=opts_full, view_area=areas)[0]
    )(logits)
    l_chunk, g_chunk = jax.value_and_grad(
        lambda x: compute_cls_ssl_loss(x, options=opts_chunk, view_area=areas)[0]
    )(logits)
    np.testing.assert_allclose(float(l_chunk), float(l_full), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(g_chunk), np.asarray(g_full), atol=1e-5, rtol=1e-5)


def test_roi_tangent_loss_zero_radial_force_and_1_homogeneity():
    model = ViT_Tiny(num_classes=10, out_dims=32, patch_size=4, roi_head=True, dtype="float32")
    rng = jax.random.PRNGKey(0)
    variables = model.init({"params": rng, "dropout": rng}, jnp.ones((1, 16, 16, 3)), train=True)

    # 1. Predictor preserves exact per-token RMS radius (1-homogeneous).
    x = jax.random.normal(jax.random.PRNGKey(1), (4, 9, 192))
    y = model.apply(variables, x, method="roi_predictor_forward")
    r_x = jnp.sqrt(jnp.mean(jnp.square(x), axis=-1))
    r_y = jnp.sqrt(jnp.mean(jnp.square(y), axis=-1))
    np.testing.assert_allclose(np.asarray(r_y), np.asarray(r_x), atol=1e-5, rtol=1e-5)

    # 2. RoI loss gradient wrt local patch tokens has zero radial component (<g, x> == 0).
    g_tok = jax.random.normal(jax.random.PRNGKey(2), (2, 2, 16, 192))
    l_tok = jax.random.normal(jax.random.PRNGKey(3), (2, 2, 4, 192))
    # Overlapping crop boxes [y0, x0, y1, x1, flip]
    boxes = jnp.array(
        [
            [
                [0.0, 0.0, 1.0, 1.0, 0.0],
                [0.0, 0.0, 1.0, 1.0, 1.0],
                [0.2, 0.2, 0.8, 0.8, 0.0],
                [0.1, 0.1, 0.7, 0.7, 1.0],
            ]
        ]
        * 2,
        dtype=jnp.float32,
    )

    def _roi_fn(lt):
        loss, _ = compute_roi_patch_align_loss(
            g_tok,
            lt,
            None,
            boxes,
            predictor_fn=lambda t: model.apply(variables, t, method="roi_predictor_forward"),
            roi_scale=1.0,
        )
        return loss

    loss_val, g_l = jax.value_and_grad(_roi_fn)(l_tok)
    assert float(loss_val) > 0.0 and np.isfinite(float(loss_val))
    radial_dot = jnp.sum(g_l * l_tok, axis=-1)
    # Tangent projection removes radial gradient on every single token
    np.testing.assert_allclose(np.asarray(radial_dot), 0.0, atol=1e-4)

    # 3. roi_scale=0 yields exact zero loss
    loss_zero, _ = compute_roi_patch_align_loss(
        g_tok,
        l_tok,
        None,
        boxes,
        predictor_fn=lambda t: model.apply(variables, t, method="roi_predictor_forward"),
        roi_scale=0.0,
    )
    assert float(loss_zero) == 0.0
