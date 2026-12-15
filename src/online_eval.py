# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Online and final evaluation helpers with CPU staging and local Trackio logging."""

from __future__ import annotations

import os
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.jax_utils import prefetch_to_device
from tqdm import tqdm

from src.augmentations import normalize
from src.dataset import get_np_dataset, get_num_batches, load_dataset
from src.loss import get_sq_dist
from src.metric_utils import calculate_knn_accuracies, calculate_knn_accuracy
from src.plotting_utils import plot_pca_embs
from src.tracking import log_metrics, make_image, make_video


@partial(jax.pmap, static_broadcasted_argnums=[4])
def test_step(params, batch_stats, images, labels, model_apply_fn):
    del labels
    images = images.astype(jnp.float32) / 255.0
    images = normalize(images)
    bs, h, w, c = images.shape
    images = jnp.reshape(images, (bs, h, w, c))
    embeddings, embeddings_linear, logits, centroids = model_apply_fn(
        {"params": params, "batch_stats": batch_stats}, images, train=False
    )
    embeddings = jnp.reshape(embeddings, (bs, 1, embeddings.shape[-1]))
    embeddings_linear = jnp.reshape(
        embeddings_linear, (bs, 1, embeddings_linear.shape[-1])
    )
    logits = jnp.reshape(logits, (bs, 1, logits.shape[-1]))
    return (
        embeddings.astype("float32"),
        embeddings_linear.astype("float32"),
        logits.astype("float32"),
        centroids.astype("float32")
        if centroids is not None
        else jnp.zeros((1, 1), dtype=jnp.float32),
    )


test_step.__test__ = False


@partial(jax.pmap, static_broadcasted_argnums=[3, 4])
def test_step_nblocks(params, batch_stats, images, model_apply_fn, n_last_blocks):
    images = images.astype(jnp.float32) / 255.0
    images = normalize(images)
    bs, h, w, c = images.shape
    images = jnp.reshape(images, (bs, h, w, c))
    embeddings = model_apply_fn(
        {"params": params, "batch_stats": batch_stats},
        images,
        n_last_blocks=n_last_blocks,
        train=False,
        method="extract_n_last_blocks",
    )
    embeddings = jnp.reshape(embeddings, (bs, 1, embeddings.shape[-1]))
    return embeddings.astype("float32")


test_step_nblocks.__test__ = False


@partial(jax.pmap, static_broadcasted_argnums=[3, 4])
def test_step_nblocks_with_probe(
    params, batch_stats, images, model_apply_fn, n_last_blocks
):
    """Extract concatenated last-N-block k-NN features AND final-block probe outputs in one pass."""
    images = images.astype(jnp.float32) / 255.0
    images = normalize(images)
    bs, h, w, c = images.shape
    images = jnp.reshape(images, (bs, h, w, c))
    embeddings, embeddings_linear, logits, centroids = model_apply_fn(
        {"params": params, "batch_stats": batch_stats},
        images,
        n_last_blocks=n_last_blocks,
        train=False,
        return_probe_outputs=True,
        method="extract_n_last_blocks",
    )
    embeddings = jnp.reshape(embeddings, (bs, 1, embeddings.shape[-1]))
    if embeddings_linear is None:
        embeddings_linear = jnp.zeros((bs, 1, 1), dtype=jnp.float32)
    else:
        embeddings_linear = jnp.reshape(
            embeddings_linear, (bs, 1, embeddings_linear.shape[-1])
        )
    logits = jnp.reshape(logits, (bs, 1, logits.shape[-1]))
    return (
        embeddings.astype("float32"),
        embeddings_linear.astype("float32"),
        logits.astype("float32"),
        centroids.astype("float32")
        if centroids is not None
        else jnp.zeros((1, 1), dtype=jnp.float32),
    )


test_step_nblocks_with_probe.__test__ = False


@partial(jax.pmap, static_broadcasted_argnums=[4, 5])
def test_step_with_cls_cert(
    params, batch_stats, images, labels, model_apply_fn, base_pooling
):
    """Single-forward ViT test step extracting base ``embs``, ``[CLS]``, ``certainty`` pool, and probe."""
    del labels
    images = images.astype(jnp.float32) / 255.0
    images = normalize(images)
    bs, h, w, c = images.shape
    images = jnp.reshape(images, (bs, h, w, c))
    vars_dict = {"params": params, "batch_stats": batch_stats}
    tokens, x_prenorm = model_apply_fn(
        vars_dict, images, train=False, method="encode_tokens"
    )
    x_pool, embs, _tok_seq = model_apply_fn(
        vars_dict, tokens, x_prenorm, method="pool_tokens"
    )
    _, cls_embs, _ = model_apply_fn(
        vars_dict, tokens, x_prenorm, pooling="cls", method="pool_tokens"
    )
    if base_pooling == "certainty":
        cert_embs = jnp.zeros((bs, 1), dtype=jnp.float32)
    else:
        _, cert_embs, _ = model_apply_fn(
            vars_dict, tokens, x_prenorm, pooling="certainty", method="pool_tokens"
        )
    _, embeddings_linear, logits, centroids = model_apply_fn(
        vars_dict, x_pool, embs, None, train=False, method="heads_from_pooled"
    )
    embs = jnp.reshape(embs, (bs, 1, embs.shape[-1]))
    cls_embs = jnp.reshape(cls_embs, (bs, 1, cls_embs.shape[-1]))
    cert_embs = jnp.reshape(cert_embs, (bs, 1, cert_embs.shape[-1]))
    if embeddings_linear is None:
        embeddings_linear = jnp.zeros((bs, 1, 1), dtype=jnp.float32)
    else:
        embeddings_linear = jnp.reshape(
            embeddings_linear, (bs, 1, embeddings_linear.shape[-1])
        )
    logits = jnp.reshape(logits, (bs, 1, logits.shape[-1]))
    return (
        embs.astype("float32"),
        cls_embs.astype("float32"),
        cert_embs.astype("float32"),
        embeddings_linear.astype("float32"),
        logits.astype("float32"),
        centroids.astype("float32")
        if centroids is not None
        else jnp.zeros((1, 1), dtype=jnp.float32),
    )


test_step_with_cls_cert.__test__ = False


def calculate_loo_ncm_accuracy(
    embeddings,
    labels,
    num_classes: int,
    *,
    standardize: bool = False,
    chunk_size: int = 4096,
) -> float:
    """Compute exact zero-leakage Leave-One-Out Nearest-Class-Mean (LOO-NCM) accuracy on CPU."""
    num_classes = int(num_classes)
    y = np.asarray(jax.device_get(labels), dtype=np.int64).reshape(-1)
    n = int(y.shape[0])
    if n <= 1 or num_classes <= 0 or int(embeddings.shape[0]) != n:
        return 0.0
    d = int(embeddings.shape[1])
    if d <= 0:
        return 0.0

    step = max(1, int(chunk_size) * 4)
    mu_gal: np.ndarray | None = None
    inv_sd_gal: np.ndarray | None = None
    if standardize:
        sx = np.zeros((d,), dtype=np.float64)
        for s in range(0, n, step):
            sx += np.sum(np.asarray(embeddings[s : s + step], dtype=np.float64), axis=0)
        mu64 = sx / float(n)
        ssq = np.zeros((d,), dtype=np.float64)
        for s in range(0, n, step):
            diff = np.asarray(embeddings[s : s + step], dtype=np.float64) - mu64[None, :]
            ssq += np.sum(np.square(diff), axis=0)
        mu_gal = mu64.reshape(1, d).astype(np.float32)
        inv_sd_gal = (1.0 / (np.sqrt(ssq / float(n)) + 1e-6)).reshape(1, d).astype(
            np.float32
        )

    def _get_chunk(s_idx: int, e_idx: int) -> np.ndarray:
        blk = np.asarray(embeddings[s_idx:e_idx], dtype=np.float32)
        if standardize:
            assert mu_gal is not None and inv_sd_gal is not None
            return (blk - mu_gal) * inv_sd_gal
        return blk

    in_range = (y >= 0) & (y < num_classes)
    safe_y = np.where(in_range, y, num_classes)
    counts = np.bincount(safe_y, minlength=num_classes + 1)[:num_classes]
    is_singleton = counts <= 1
    clipped_y = np.clip(y, 0, max(0, num_classes - 1))
    valid_eval = np.where(in_range, ~is_singleton[clipped_y], False)
    n_valid = int(np.sum(valid_eval))
    if n_valid <= 0:
        return 0.0

    sums = np.zeros((num_classes, d), dtype=np.float64)
    for s in range(0, n, step):
        e = min(n, s + step)
        v_sub = in_range[s:e]
        if not np.any(v_sub):
            continue
        np.add.at(sums, y[s:e][v_sub], _get_chunk(s, e)[v_sub].astype(np.float64))

    present = counts > 0
    centroids = (sums / np.maximum(counts[:, None], 1).astype(np.float64)).astype(
        np.float32
    )
    c_sq = np.sum(np.square(centroids), axis=-1)[None, :]
    loo_factors = np.where(
        counts > 1,
        np.square(counts.astype(np.float64) / np.maximum(counts - 1, 1).astype(np.float64)),
        1.0,
    ).astype(np.float32)

    q_step = max(1, int(chunk_size))
    hits = 0
    for s in range(0, n, q_step):
        e = min(n, s + q_step)
        v_sub = valid_eval[s:e]
        if not np.any(v_sub):
            continue
        xb = _get_chunk(s, e)
        yb = y[s:e]
        x_sq = np.sum(np.square(xb), axis=-1, keepdims=True)
        d2 = np.maximum(0.0, x_sq - 2.0 * (xb @ centroids.T) + c_sq)
        rows = np.arange(e - s, dtype=np.int64)[v_sub]
        true_c = yb[v_sub]
        d2[rows, true_c] = d2[rows, true_c] * loo_factors[true_c]
        if not np.all(present):
            d2[:, ~present] = np.inf
        preds = np.argmin(d2, axis=-1)
        hits += int(np.sum((preds == yb) & v_sub))

    return float(hits / float(n_valid))


def calculate_loo_ridge_accuracy(
    embeddings,
    labels,
    num_classes: int,
    *,
    lam_per_n: float = 0.01,
    chunk_size: int = 4096,
) -> float:
    """Compute exact zero-leakage Sherman-Morrison Leave-One-Out Ridge Probe accuracy."""
    num_classes = int(num_classes)
    y_all = np.asarray(jax.device_get(labels), dtype=np.int64).reshape(-1)
    n_all = int(y_all.shape[0])
    if n_all <= 1 or num_classes <= 0 or int(embeddings.shape[0]) != n_all:
        return 0.0
    d = int(embeddings.shape[1])
    if d <= 0:
        return 0.0

    in_range = (y_all >= 0) & (y_all < num_classes)
    if int(np.sum(in_range)) <= 1:
        return 0.0

    safe_y = np.where(in_range, y_all, num_classes)
    counts = np.bincount(safe_y, minlength=num_classes + 1)[:num_classes]
    is_singleton = counts <= 1
    clipped_y = np.clip(y_all, 0, max(0, num_classes - 1))
    valid_eval = np.where(in_range, ~is_singleton[clipped_y], False)
    n_eval = int(np.sum(valid_eval))
    if n_eval <= 0:
        return 0.0

    n_fit = int(np.sum(in_range))
    step = max(1, int(chunk_size) * 4)
    sx = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_all, step):
        v = in_range[s : s + step]
        if np.any(v):
            sx += np.sum(np.asarray(embeddings[s : s + step], dtype=np.float64)[v], axis=0)
    mu64 = sx / float(n_fit)
    ssq = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_all, step):
        v = in_range[s : s + step]
        if np.any(v):
            diff = np.asarray(embeddings[s : s + step], dtype=np.float64)[v] - mu64[None, :]
            ssq += np.sum(np.square(diff), axis=0)
    mu_f32 = mu64.reshape(1, d).astype(np.float32)
    inv_sd_f32 = (1.0 / (np.sqrt(ssq / float(n_fit)) + 1e-6)).reshape(1, d).astype(
        np.float32
    )

    p = d + 1
    gram = np.zeros((p, p), dtype=np.float64)
    rhs = np.zeros((p, num_classes), dtype=np.float64)
    q_step = max(1, int(chunk_size))

    def _design_chunk(s_idx: int, e_idx: int) -> np.ndarray:
        blk = (np.asarray(embeddings[s_idx:e_idx], dtype=np.float32) - mu_f32) * inv_sd_f32
        ones = np.ones((e_idx - s_idx, 1), dtype=np.float32)
        return np.concatenate([blk, ones], axis=1)

    for s in range(0, n_all, q_step):
        e = min(n_all, s + q_step)
        v = in_range[s:e]
        if not np.any(v):
            continue
        xb = _design_chunk(s, e)[v].astype(np.float64)
        yb = y_all[s:e][v]
        gram += xb.T @ xb
        np.add.at(rhs.T, yb, xb)

    reg = max(float(lam_per_n) * float(n_fit), 1e-4)
    diag_idx = np.arange(d)
    gram[diag_idx, diag_idx] += reg
    gram[d, d] += 1e-4

    try:
        gram_inv = np.linalg.inv(gram)
    except np.linalg.LinAlgError:
        gram_inv = np.linalg.pinv(gram)
    w_f64 = gram_inv @ rhs
    present = counts > 0

    eval_step = max(1, min(q_step, 2048))
    hits = 0
    for s in range(0, n_all, eval_step):
        e = min(n_all, s + eval_step)
        v_eval = valid_eval[s:e]
        if not np.any(v_eval):
            continue
        xb = _design_chunk(s, e).astype(np.float64)
        yb = y_all[s:e]
        scores = xb @ w_f64
        h_lev = np.clip(np.sum(xb * (xb @ gram_inv), axis=1), 0.0, 1.0 - 1e-12)
        rows = np.arange(e - s, dtype=np.int64)[v_eval]
        true_c = yb[v_eval]
        scores[rows, true_c] = scores[rows, true_c] - h_lev[v_eval]
        if not np.all(present):
            scores[:, ~present] = -np.inf
        preds = np.argmax(scores, axis=1)
        hits += int(np.sum((preds == yb) & v_eval))

    return float(hits / float(n_eval))


def data_iterator(ds):
    n_dev = jax.local_device_count()
    for batch in get_np_dataset(ds):
        batch_size_per_device = batch["images"].shape[0] // n_dev
        images = batch["images"].reshape(
            (n_dev, batch_size_per_device, *batch["images"].shape[1:])
        )
        labels = batch["label"].reshape(
            (n_dev, batch_size_per_device, *batch["label"].shape[1:])
        )
        out = {"images": images, "label": labels}
        if "valid_hw" in batch:
            out["valid_hw"] = batch["valid_hw"].reshape(
                (n_dev, batch_size_per_device, *batch["valid_hw"].shape[1:])
            )
        yield out


def eval_test_sets(
    config,
    test_ds,
    model,
    eval_params,
    eval_batch_stats,
    desc: str,
    *,
    return_extra_metrics: bool = False,
    keep_cls_cert_embs: bool = False,
):
    """Full validation pass: k-NN, online centroid probe, and read-only ``[CLS+Cert]`` metrics."""
    embs_l, embs_lin_l, logits_l, labels_l = [], [], [], []
    cls_embs_l, cert_embs_l = [], []
    base_pooling = str(getattr(config, "pooling", "certainty"))
    has_cls_branch = return_extra_metrics and bool(getattr(config, "use_cls_token", True))
    test_iter = prefetch_to_device(data_iterator(test_ds), size=2)
    num_test_batches = get_num_batches(test_ds, config, "test")

    cpu_dev = jax.devices("cpu")[0]
    centroids = None
    try:
        for batch in tqdm(
            test_iter,
            total=num_test_batches,
            desc=desc,
            leave=False,
            bar_format="{l_bar}{bar:10}{r_bar}{bar:-10b}",
        ):
            images = batch["images"]
            labels = batch["label"]
            if has_cls_branch:
                embs, cls_b, cert_b, embs_linear, logits, centroids = (
                    test_step_with_cls_cert(
                        eval_params,
                        eval_batch_stats,
                        images,
                        labels,
                        model.apply,
                        base_pooling,
                    )
                )
                cls_b = jax.device_put(cls_b, cpu_dev)
                cls_embs_l.append(cls_b.reshape(-1, *cls_b.shape[-2:]))
                if base_pooling != "certainty":
                    cert_b = jax.device_put(cert_b, cpu_dev)
                    cert_embs_l.append(cert_b.reshape(-1, *cert_b.shape[-2:]))
            else:
                embs, embs_linear, logits, centroids = test_step(
                    eval_params, eval_batch_stats, images, labels, model.apply
                )
            embs = jax.device_put(embs, cpu_dev)
            embs_linear = jax.device_put(embs_linear, cpu_dev)
            logits = jax.device_put(logits, cpu_dev)
            labels = jax.device_put(labels, cpu_dev)
            centroids = jax.device_put(centroids, cpu_dev)

            embs_l.append(embs.reshape(-1, *embs.shape[-2:]))
            embs_lin_l.append(embs_linear.reshape(-1, *embs_linear.shape[-2:]))
            logits_l.append(logits.reshape(-1, *logits.shape[-2:]))
            labels_l.append(labels.reshape(-1))
    finally:
        if hasattr(test_iter, "close"):
            test_iter.close()
        del test_iter

    extra_metrics: dict[str, object] = {}
    with jax.default_device(cpu_dev):
        embs = jnp.concatenate(embs_l, axis=0).squeeze(axis=1)
        embs_lin = jnp.concatenate(embs_lin_l, axis=0).squeeze(axis=1)
        logits = jnp.concatenate(logits_l, axis=0).squeeze(axis=1)
        labels = jnp.concatenate(labels_l, axis=0)
        del embs_l, embs_lin_l, logits_l, labels_l

        mean_norm = jnp.mean(jnp.linalg.norm(embs, axis=-1))

        knn_base = None
        if return_extra_metrics:
            knn_base = calculate_knn_accuracies(
                embs,
                embs,
                labels,
                num_classes=config.num_classes,
                ks=(1, 20),
                chunk_size=config.knn_chunk_size,
            )
            knn_acc = knn_base[1]
            if base_pooling == "certainty":
                extra_metrics["b1_cert_1nn_acc"] = float(knn_base[1])
                extra_metrics["b1_cert_20nn_acc"] = float(knn_base[20])
                extra_metrics["b1_cert_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    embs, labels, config.num_classes, standardize=False
                )
                extra_metrics["b1_cert_zscore_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    embs, labels, config.num_classes, standardize=True
                )
                extra_metrics["b1_cert_loo_ridge_acc"] = calculate_loo_ridge_accuracy(
                    embs, labels, config.num_classes
                )
            elif not has_cls_branch:
                extra_metrics["base_1nn_acc"] = float(knn_base[1])
                extra_metrics["base_20nn_acc"] = float(knn_base[20])
                extra_metrics["base_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    embs, labels, config.num_classes, standardize=False
                )
                extra_metrics["base_zscore_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    embs, labels, config.num_classes, standardize=True
                )
                extra_metrics["base_loo_ridge_acc"] = calculate_loo_ridge_accuracy(
                    embs, labels, config.num_classes
                )
        else:
            knn_acc = calculate_knn_accuracy(
                embs,
                embs,
                labels,
                num_classes=config.num_classes,
                k=1,
                chunk_size=config.knn_chunk_size,
            )

        cent_acc = (
            jnp.argmax(
                -get_sq_dist(
                    jnp.reshape(embs_lin, (-1, embs_lin.shape[-1])),
                    centroids[0].reshape(-1, centroids[0].shape[-1]),
                ),
                axis=-1,
            )
            == labels.reshape(-1)
        ).mean()

        if has_cls_branch:
            cls_embs = jnp.concatenate(cls_embs_l, axis=0).squeeze(axis=1)
            del cls_embs_l
            if base_pooling == "certainty":
                cert_embs_full = embs
            else:
                cert_embs_full = jnp.concatenate(cert_embs_l, axis=0).squeeze(axis=1)
                knn_cert = calculate_knn_accuracies(
                    cert_embs_full,
                    cert_embs_full,
                    labels,
                    num_classes=config.num_classes,
                    ks=(1, 20),
                    chunk_size=config.knn_chunk_size,
                )
                extra_metrics["b1_cert_1nn_acc"] = float(knn_cert[1])
                extra_metrics["b1_cert_20nn_acc"] = float(knn_cert[20])
                extra_metrics["b1_cert_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    cert_embs_full, labels, config.num_classes, standardize=False
                )
                extra_metrics["b1_cert_zscore_loo_ncm_acc"] = calculate_loo_ncm_accuracy(
                    cert_embs_full, labels, config.num_classes, standardize=True
                )
                extra_metrics["b1_cert_loo_ridge_acc"] = calculate_loo_ridge_accuracy(
                    cert_embs_full, labels, config.num_classes
                )
            del cert_embs_l
            if base_pooling == "cls_certainty":
                embs_cls_cert = embs
            else:
                embs_cls_cert = jnp.concatenate([cls_embs, cert_embs_full], axis=-1)

            cls_norm = float(jnp.mean(jnp.linalg.norm(cls_embs, axis=-1)))
            cls_cert_norm = float(jnp.mean(jnp.linalg.norm(embs_cls_cert, axis=-1)))
            cls_1nn = calculate_knn_accuracy(
                cls_embs,
                cls_embs,
                labels,
                num_classes=config.num_classes,
                k=1,
                chunk_size=config.knn_chunk_size,
            )
            if base_pooling == "cls_certainty" and knn_base is not None:
                knn_cls_cert = knn_base
            else:
                knn_cls_cert = calculate_knn_accuracies(
                    embs_cls_cert,
                    embs_cls_cert,
                    labels,
                    num_classes=config.num_classes,
                    ks=(1, 20),
                    chunk_size=config.knn_chunk_size,
                )
            extra_metrics.update(
                {
                    "cls_1nn_acc": float(cls_1nn),
                    "cls_norm": cls_norm,
                    "cls_cert_1nn_acc": float(knn_cls_cert[1]),
                    "cls_cert_20nn_acc": float(knn_cls_cert[20]),
                    "cls_cert_loo_ncm_acc": float(
                        calculate_loo_ncm_accuracy(
                            embs_cls_cert, labels, config.num_classes, standardize=False
                        )
                    ),
                    "cls_cert_zscore_loo_ncm_acc": float(
                        calculate_loo_ncm_accuracy(
                            embs_cls_cert, labels, config.num_classes, standardize=True
                        )
                    ),
                    "cls_cert_loo_ridge_acc": float(
                        calculate_loo_ridge_accuracy(
                            embs_cls_cert, labels, config.num_classes
                        )
                    ),
                    "cls_cert_norm": cls_cert_norm,
                }
            )
            if keep_cls_cert_embs:
                extra_metrics["_cls_cert_embs"] = np.asarray(embs_cls_cert)
            del cls_embs, cert_embs_full, embs_cls_cert

    base_out = (
        float(knn_acc),
        float(cent_acc),
        float(mean_norm),
        embs,
        embs_lin,
        logits,
        labels,
    )
    if return_extra_metrics:
        return (*base_out, extra_metrics)
    return base_out


def eval_model(
    config,
    test_ds,
    model,
    params,
    batch_stats,
    eval_name: str,
    step: int | None = None,
    center_crop_train: bool = True,
) -> dict[str, float]:
    """Evaluate k-NN (Test/Test and/or Train/Test) with CPU staging and Trackio logging."""
    all_eval_metrics: dict[str, float] = {}
    test_embeddings_list = []
    test_embeddings_linear_list = []
    test_logits_list = []
    test_labels_list = []

    cpu_dev = jax.devices("cpu")[0]
    test_iter = prefetch_to_device(data_iterator(test_ds), size=2)
    try:
        for batch in test_iter:
            images = batch["images"]
            labels = batch["label"]
            embs, embs_linear, logits, _centroids = test_step(
                params, batch_stats, images, labels, model.apply
            )
            embs = jax.device_put(embs, cpu_dev)
            embs_linear = jax.device_put(embs_linear, cpu_dev)
            logits = jax.device_put(logits, cpu_dev)
            labels = jax.device_put(labels, cpu_dev)

            test_embeddings_list.append(embs.reshape(-1, embs.shape[-1]))
            test_embeddings_linear_list.append(
                embs_linear.reshape(-1, embs_linear.shape[-1])
            )
            test_logits_list.append(logits.reshape(-1, logits.shape[-1]))
            test_labels_list.append(labels.reshape(-1))
    finally:
        if hasattr(test_iter, "close"):
            test_iter.close()
        del test_iter

    with jax.default_device(cpu_dev):
        test_embeddings = jnp.concatenate(test_embeddings_list, axis=0)
        test_embeddings_linear = jnp.concatenate(test_embeddings_linear_list, axis=0)
        test_logits = jnp.concatenate(test_logits_list, axis=0)
        test_labels = jnp.concatenate(test_labels_list, axis=0)

        if config.eval_against in ["test", "both"]:
            test_metrics = {}
            ks_req = [int(k) for k in config.eval_ks]
            acc_map = calculate_knn_accuracies(
                test_embeddings,
                test_embeddings,
                test_labels,
                num_classes=config.num_classes,
                ks=ks_req,
                chunk_size=config.knn_chunk_size,
            )
            for k in ks_req:
                accuracy = acc_map[k]
                print(f"{eval_name} k-NN (k={k}) Accuracy (Test/Test): {accuracy:.4f}")
                test_metrics[f"Evals/{eval_name} k-NN (k={k}) Accuracy (Test/Test)"] = (
                    float(accuracy)
                )
            all_eval_metrics.update(test_metrics)

    if config.eval_against in ["train", "both"]:
        train_ds = load_dataset(
            split="train",
            dataset=config.dataset,
            img_size=config.img_size,
            base_size=config.base_size,
            batch_size=min(config.batch_size, 256),
            augs=None,
            force_rebuild_cache=getattr(config, "rebuild_cache", False),
            seed=getattr(config, "seed", 42),
            center_crop=center_crop_train,
            shuffle=False,
            use_bbox_crop=bool(getattr(config, "use_bbox_crop", True)),
        )
        train_embeddings_list = []
        train_labels_list = []
        train_iter = prefetch_to_device(data_iterator(train_ds), size=2)
        try:
            for batch in train_iter:
                images = batch["images"]
                labels = batch["label"]
                embs, _embs_linear, _logits, _centroids = test_step(
                    params, batch_stats, images, labels, model.apply
                )
                embs = jax.device_put(embs, cpu_dev)
                labels = jax.device_put(labels, cpu_dev)
                train_embeddings_list.append(embs.reshape(-1, embs.shape[-1]))
                train_labels_list.append(labels.reshape(-1))
        finally:
            if hasattr(train_iter, "close"):
                train_iter.close()
            del train_iter

        with jax.default_device(cpu_dev):
            train_embeddings = jnp.concatenate(train_embeddings_list, axis=0)
            train_labels = jnp.concatenate(train_labels_list, axis=0).squeeze()
            train_metrics = {}
            ks_req = [int(k) for k in config.eval_ks]
            acc_map = calculate_knn_accuracies(
                test_embeddings,
                train_embeddings,
                test_labels,
                train_labels,
                num_classes=config.num_classes,
                ks=ks_req,
                chunk_size=config.knn_chunk_size,
            )
            for k in ks_req:
                accuracy = acc_map[k]
                print(f"{eval_name} k-NN (k={k}) Accuracy (Train/Test): {accuracy:.4f}")
                train_metrics[
                    f"Evals/{eval_name} k-NN (k={k}) Accuracy (Train/Test)"
                ] = float(accuracy)
        all_eval_metrics.update(train_metrics)

    if all_eval_metrics:
        log_metrics(all_eval_metrics, step=step)

    if getattr(config, "labels", None) is not None and config.num_classes == len(
        config.labels
    ):
        print("Saving PCA transforms.")
        output_dir = os.path.join(config.output_dir, eval_name)
        os.makedirs(output_dir, exist_ok=True)
        plot_pca_embs(
            test_embeddings,
            test_labels,
            config.labels,
            output_dir + "/",
            animate=True,
            label_prefix="embeddings",
        )
        media_metrics = {}
        img_obj = make_image(
            os.path.join(output_dir, "embeddings_pca_plot.png"),
            caption=f"PCA Plot of {eval_name} Embeddings, Colored by Class",
        )
        vid_obj = make_video(
            os.path.join(output_dir, "embeddings_pca_rotation.mp4"),
            caption=f"Animation of PCA of {eval_name} Embeddings, Colored by Class",
            fps=15,
            format="mp4",
        )
        if img_obj is not None:
            media_metrics[f"{eval_name}_image_embeddings"] = img_obj
        if vid_obj is not None:
            media_metrics[f"{eval_name}_video_embeddings"] = vid_obj
        if media_metrics:
            log_metrics(media_metrics, step=step)

    del test_embeddings_linear, test_logits
    return all_eval_metrics
