# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Tests for Appendix D Semi-Supervised Learning, within-class ZCA, and tri-modal abstention."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from src.semisl import (
    SemiSslOptions,
    auroc_and_fpr95,
    build_stratified_label_mask,
    compute_euclidean_semisl_loss,
    compute_trimodal_confidence,
    fit_within_class_zca,
    init_subprototypes_kmeans,
)


def test_within_class_zca_and_trimodal_abstention():
    rng = np.random.default_rng(0)
    num_classes, dim = 5, 12
    centers = rng.normal(0.0, 3.5, size=(num_classes, dim)).astype(np.float32)

    xs, ys = [], []
    for c in range(num_classes):
        xs.append(centers[c] + rng.normal(0.0, 0.25, size=(20, dim)).astype(np.float32))
        ys.append(np.full(20, c, dtype=np.int32))
    x_all = np.concatenate(xs, axis=0)
    y_all = np.concatenate(ys, axis=0)

    mask = build_stratified_label_mask(y_all, label_fraction=0.20, num_classes=num_classes, seed=42)
    assert int(mask.sum()) == 20

    mu, w = fit_within_class_zca(x_all[mask], y_all[mask], num_classes=num_classes)
    z_lbl = (x_all[mask] - mu) @ w
    protos = init_subprototypes_kmeans(z_lbl, y_all[mask], num_classes=num_classes, num_subprototypes=2, seed=42)
    assert protos.shape == (num_classes, 2, dim)

    # In-distribution multi-view cluster near class 0 vs near-origin dead-stream noise
    id_views = jnp.asarray(
        np.stack([z_lbl[:4] + rng.normal(0.0, 0.05, size=(4, dim)) for _ in range(3)], axis=1),
        dtype=jnp.float32,
    )
    dead_views = jnp.asarray(rng.normal(0.0, 0.02, size=(4, 3, dim)), dtype=jnp.float32)
    protos_j = jnp.asarray(protos, dtype=jnp.float32)

    id_conf = np.asarray(compute_trimodal_confidence(id_views, protos_j)["confidence_score"])
    dead_conf = np.asarray(compute_trimodal_confidence(dead_views, protos_j)["confidence_score"])
    metrics = auroc_and_fpr95(id_conf, dead_conf)
    assert metrics["auroc"] > 0.95


def test_euclidean_semisl_loss_finite_gradients():
    rng = np.random.default_rng(7)
    embs = jnp.asarray(rng.normal(0.0, 1.0, size=(8, 3, 12)), dtype=jnp.float32)
    labels = jnp.array([0, 1, 2, 3, -1, -1, -1, -1], dtype=jnp.int32)
    protos = jnp.asarray(rng.normal(0.0, 1.0, size=(4, 2, 12)), dtype=jnp.float32)
    opts = SemiSslOptions(num_classes=4, num_subprototypes=2, use_trimodal_pseudolabel=True)

    def _loss(e, p):
        loss_val, _ = compute_euclidean_semisl_loss(e, labels, p, options=opts, pseudo_active=True)
        return loss_val

    val, (g_e, g_p) = jax.value_and_grad(_loss, argnums=(0, 1))(embs, protos)
    assert np.isfinite(float(val))
    assert jnp.all(jnp.isfinite(g_e))
    assert jnp.all(jnp.isfinite(g_p))
