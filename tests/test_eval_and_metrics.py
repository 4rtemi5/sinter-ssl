# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Tests for Power-ZCA k-NN, NCM, LOO diagnostics, readout slicing, and dense localization taps."""

from __future__ import annotations

import numpy as np

from scripts.eval_benchmark import (
    _norm_gauge_stats,
    extract_single_readout,
    readout_names_for_model,
)
from scripts.eval_dense_localization import (
    box_iou_xyxy,
    compute_patch_maps,
    fast_binary_auroc,
    otsu_threshold,
)
from src.metric_utils import (
    LazyAffineGallery,
    apply_linear_whitening,
    calculate_knn_accuracies,
    evaluate_nearest_class_mean,
    fit_unsupervised_zca_family,
)
from src.online_eval import calculate_loo_ncm_accuracy, calculate_loo_ridge_accuracy


def _make_clustered_data(n_per_class=25, num_classes=4, dim=16, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 3.0, size=(num_classes, dim)).astype(np.float32)
    xs, ys = [], []
    for c in range(num_classes):
        xs.append(centers[c] + rng.normal(0.0, 0.3, size=(n_per_class, dim)).astype(np.float32))
        ys.append(np.full(n_per_class, c, dtype=np.int32))
    return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)


def test_power_zca_lazy_gallery_knn_and_ncm():
    x_tr, y_tr = _make_clustered_data(30, 4, 16, seed=1)
    x_te, y_te = _make_clustered_data(10, 4, 16, seed=1)

    mu, w_map = fit_unsupervised_zca_family(x_tr, reg=0.05, powers=(0.5, 0.75, 1.0))
    w = w_map[0.75]
    g_eager = apply_linear_whitening(x_tr, mu, w)
    g_lazy = LazyAffineGallery(x_tr, mu, proj=w)
    q = apply_linear_whitening(x_te, mu, w)

    acc_eager = calculate_knn_accuracies(
        q, g_eager, y_te, y_tr, num_classes=4, ks=(1, 5), metric="cosine", weighting="temperature"
    )
    acc_lazy = calculate_knn_accuracies(
        q, g_lazy, y_te, y_tr, num_classes=4, ks=(1, 5), metric="cosine", weighting="temperature"
    )
    assert acc_eager[1] > 0.95
    np.testing.assert_allclose(acc_lazy[1], acc_eager[1], atol=1e-6)
    np.testing.assert_allclose(acc_lazy[5], acc_eager[5], atol=1e-6)

    for mode in ("raw", "zscore", "simpleshot", "zca"):
        res = evaluate_nearest_class_mean(x_tr, y_tr, x_te, y_te, num_classes=4, mode=mode)
        assert res["top1"] > 0.95

    assert calculate_loo_ncm_accuracy(x_tr, y_tr, num_classes=4) > 0.95
    assert calculate_loo_ridge_accuracy(x_tr, y_tr, num_classes=4) > 0.95


def test_readout_slicing_and_gauge_stats():
    d = 8
    x_all = np.arange(5 * 12 * d, dtype=np.float32).reshape(5, 12 * d)
    names = readout_names_for_model(has_cls=True)
    assert "b1_cert" in names and "b4_cls_dual" in names
    assert extract_single_readout(x_all, "b1_cert", has_cls=True).shape == (5, d)
    assert extract_single_readout(x_all, "b1_cls_cert", has_cls=True).shape == (5, 2 * d)
    assert extract_single_readout(x_all, "b4_cls_dual", has_cls=True).shape == (5, 12 * d)

    st = _norm_gauge_stats({"scale": np.ones(16, dtype=np.float32)})
    np.testing.assert_allclose(st["l2_norm"], 4.0)
    np.testing.assert_allclose(st["participation_ratio"], 16.0)


def test_dense_localization_maps_otsu_and_auroc():
    rng = np.random.default_rng(4)
    # 4x4 grid with high-energy 2x2 center foreground object
    enc = rng.normal(0.0, 0.1, size=(2, 16, 12)).astype(np.float32)
    fg_idx = [5, 6, 9, 10]
    enc[:, fg_idx, :] += 2.5
    maps = compute_patch_maps(enc, enc, enc, key_seq=enc, include_spectral=True)
    for k in ("enc_cmag", "prenorm_cmag", "head_cmag", "lost", "euc_tokencut"):
        assert k in maps and maps[k].shape == (2, 16)
        assert np.all(np.isfinite(maps[k]))

    smap = np.zeros((16, 16), dtype=np.float32)
    smap[4:12, 4:12] = 0.9
    gt_mask = np.zeros((16, 16), dtype=bool)
    gt_mask[4:12, 4:12] = True
    assert fast_binary_auroc(smap, gt_mask) > 0.99
    t_otsu = otsu_threshold(smap)
    assert 0.1 < t_otsu < 0.85
    np.testing.assert_allclose(box_iou_xyxy((4, 4, 12, 12), (4, 4, 12, 12)), 1.0)
