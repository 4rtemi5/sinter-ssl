# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Standalone SSL checkpoint evaluation with CPU staging and Trackio logging."""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from flax.jax_utils import replicate

from src.checkpointing import (
    apply_checkpoint_metadata_to_config,
    build_model_from_config,
    load_checkpoint,
)
from src.dataset import get_np_dataset, load_dataset, trim_host_malloc
from src.loss import get_sq_dist
from src.metric_utils import (
    LazyAffineGallery,
    apply_linear_whitening,
    calculate_knn_accuracies,
    evaluate_nearest_class_mean,
    fit_unsupervised_zca,
)
from src.online_eval import (
    test_step as test_step_ssl,
    test_step_nblocks,
    test_step_nblocks_with_probe,
)
from src.plotting_utils import plot_pca_embs
from src.tracking import log_metrics, make_image, make_video


def _gallery_mean_inv_std(
    gallery_embs,
    eps: float = 1e-6,
    step: int = 65536,
) -> tuple[np.ndarray, np.ndarray]:
    n_gal = int(gallery_embs.shape[0])
    d = int(gallery_embs.shape[-1])
    if n_gal <= 0:
        return np.zeros((1, d), dtype=np.float32), np.ones((1, d), dtype=np.float32)
    sum_x = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_gal, step):
        sum_x += np.sum(np.asarray(gallery_embs[s : s + step], dtype=np.float64), axis=0)
    mu64 = sum_x / float(n_gal)

    sum_sq = np.zeros((d,), dtype=np.float64)
    for s in range(0, n_gal, step):
        diff = np.asarray(gallery_embs[s : s + step], dtype=np.float64) - mu64[None, :]
        sum_sq += np.sum(np.square(diff), axis=0)
    inv_std = 1.0 / (np.sqrt(sum_sq / float(n_gal)) + float(eps))
    return mu64.reshape(1, d).astype(np.float32), inv_std.reshape(1, d).astype(np.float32)


def _standardize_by_gallery(
    query_embs: jnp.ndarray,
    gallery_embs: jnp.ndarray,
    eps: float = 1e-6,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Unsupervised per-channel z-score standardization using gallery stats only.

    Computes two-pass float64 channel mean/std in chunks and pre-allocates a single
    contiguous output buffer so large galleries never incur 2x concatenation spikes.
    """
    n_gal = int(gallery_embs.shape[0])
    step = 65536
    d = int(gallery_embs.shape[-1])
    mu_np, inv_std_np = _gallery_mean_inv_std(gallery_embs, eps=eps, step=step)
    cpu_dev = jax.devices("cpu")[0]
    with jax.default_device(cpu_dev):
        q_out = jnp.asarray(
            (np.asarray(query_embs, dtype=np.float32) - mu_np) * inv_std_np,
            dtype=jnp.float32,
        )
        if query_embs is gallery_embs:
            return q_out, q_out
        if n_gal == 0:
            return q_out, jnp.asarray(gallery_embs, dtype=jnp.float32)
        g_buf = np.empty((n_gal, d), dtype=np.float32)
        for s in range(0, n_gal, step):
            e = min(n_gal, s + step)
            g_buf[s:e] = (np.asarray(gallery_embs[s:e], dtype=np.float32) - mu_np) * inv_std_np
        return q_out, jnp.asarray(g_buf, dtype=jnp.float32)


def _prepare_knn_pair(
    query_embs,
    gallery_embs,
    *,
    whitening: str,
    zca_reg: float,
    zca_power: float,
    cpu_dev,
):
    if whitening == "none":
        return query_embs, gallery_embs
    gal_bytes = int(gallery_embs.shape[0]) * int(gallery_embs.shape[1]) * 4
    use_lazy_gallery = (query_embs is not gallery_embs) and (gal_bytes > 256_000_000)
    if whitening == "zscore":
        if use_lazy_gallery:
            mu_np, inv_std_np = _gallery_mean_inv_std(gallery_embs)
            q_z = ((np.asarray(query_embs, dtype=np.float32) - mu_np) * inv_std_np).astype(
                np.float32
            )
            return q_z, LazyAffineGallery(gallery_embs, mu_np.reshape(-1), inv_sd=inv_std_np.reshape(-1))
        return _standardize_by_gallery(query_embs, gallery_embs)
    if whitening == "zca":
        mu_z, w_z = fit_unsupervised_zca(
            gallery_embs, reg=zca_reg, power=zca_power
        )
        q_w = apply_linear_whitening(query_embs, mu_z, w_z)
        if query_embs is gallery_embs:
            with jax.default_device(cpu_dev):
                q_j = jnp.asarray(q_w, dtype=jnp.float32)
                return q_j, q_j
        if use_lazy_gallery:
            return q_w, LazyAffineGallery(gallery_embs, mu_z, proj=w_z)
        g_w = apply_linear_whitening(gallery_embs, mu_z, w_z)
        with jax.default_device(cpu_dev):
            return jnp.asarray(q_w, dtype=jnp.float32), jnp.asarray(
                g_w, dtype=jnp.float32
            )
    raise ValueError(
        f"Unknown knn_whitening={whitening!r}; expected 'none', 'zscore', or 'zca'."
    )


def eval_model_ssl(
    config,
    eval_name: str,
    *,
    center_crop_train: bool = True,
    explicit_overrides: set[str] | None = None,
    max_batches: int = 0,
) -> dict[str, float]:
    """Evaluate a saved SSL checkpoint (Test/Test and Train/Test k-NN + online probe).

    Stages per-batch embeddings onto host RAM (``jax.devices("cpu")[0]``) immediately
    after each forward step so full-ImageNet (1.281M x d) concatenation never OOMs GPU
    VRAM, and uses ``center_crop=True`` on the train split so gallery features match
    the ``img_size x img_size`` (e.g. 224x224, 14x14 token grid) test geometry.
    """
    assert config.model_weights is not None, "config.model_weights must be set."

    loaded_vars, meta = load_checkpoint(config.model_weights, weights_only=True)
    if meta is not None:
        apply_checkpoint_metadata_to_config(
            config, meta, explicit_overrides=explicit_overrides
        )

    model = build_model_from_config(
        config, params_hint=loaded_vars.get("params")
    )
    params = replicate(loaded_vars["params"])
    batch_stats = replicate(loaded_vars["batch_stats"])
    del loaded_vars

    n_dev = jax.local_device_count()
    cpu_dev = jax.devices("cpu")[0]
    target_bs = max(n_dev, (int(config.eval_batch_size) // n_dev) * n_dev)

    test_ds = load_dataset(
        split="test",
        dataset=config.dataset,
        img_size=config.img_size,
        base_size=config.base_size,
        batch_size=target_bs,
        augs=None,
        drop_remainder=False,
        use_bbox_crop=bool(getattr(config, "use_bbox_crop", True)),
    )

    n_last_blocks = int(getattr(config, "n_last_blocks", 1) or 1)
    is_dual_pool = str(getattr(config, "pooling", "")) in (
        "certainty_mean",
        "dual",
        "cls_certainty",
        "cls_dual",
    )
    train_pool = getattr(config, "_train_pooling", None)
    pool_overridden = (
        train_pool is not None
        and str(getattr(config, "pooling", "")) != str(train_pool)
    )
    use_nblocks = (
        n_last_blocks > 1 or is_dual_pool or pool_overridden
    ) and str(config.arch).startswith("vit_")
    knn_standardize = bool(getattr(config, "knn_standardize", False))
    raw_whitening = str(getattr(config, "knn_whitening", "none") or "none")
    eff_whitening = (
        "zscore"
        if (raw_whitening == "none" and knn_standardize)
        else raw_whitening
    )
    zca_reg = float(getattr(config, "knn_zca_reg", 0.05))
    zca_power = float(getattr(config, "knn_zca_power", 1.0))
    knn_metric = str(getattr(config, "knn_metric", "euclidean") or "euclidean")
    knn_weighting = str(getattr(config, "knn_weighting", "uniform") or "uniform")
    knn_temperature = float(getattr(config, "knn_temperature", 0.07))
    do_eval_ncm = bool(getattr(config, "eval_ncm", False))

    test_embeddings_list = []
    test_linear_list = []
    test_labels_list = []
    host_centroids = None

    for i, batch in enumerate(get_np_dataset(test_ds)):
        if max_batches > 0 and i >= max_batches:
            break
        if i % 50 == 0:
            print(f"{eval_name}: embedding test batch {i} ...", flush=True)
        raw_imgs = np.asarray(batch["images"])
        raw_lbls = np.asarray(batch["label"]).reshape(-1)
        real_n = int(raw_imgs.shape[0])
        if real_n <= 0:
            continue
        if real_n < target_bs:
            pad_n = target_bs - real_n
            raw_imgs = np.concatenate(
                [raw_imgs, np.broadcast_to(raw_imgs[-1:], (pad_n, *raw_imgs.shape[1:]))],
                axis=0,
            )
            lbls_padded = np.concatenate(
                [raw_lbls, np.broadcast_to(raw_lbls[-1:], (pad_n,))], axis=0
            )
        else:
            lbls_padded = raw_lbls
        batch_size_per_device = target_bs // n_dev
        images = raw_imgs.reshape(
            (n_dev, batch_size_per_device, *raw_imgs.shape[1:])
        )
        labels = lbls_padded.reshape((n_dev, batch_size_per_device))

        if use_nblocks:
            embeddings, embs_linear, _logits, centroids = test_step_nblocks_with_probe(
                params, batch_stats, images, model.apply, n_last_blocks
            )
        else:
            embeddings, embs_linear, _logits, centroids = test_step_ssl(
                params, batch_stats, images, labels, model.apply
            )
        embeddings = jax.device_put(embeddings, cpu_dev)
        embs_linear = jax.device_put(embs_linear, cpu_dev)
        labels_host = jax.device_put(jnp.asarray(raw_lbls), cpu_dev)
        if host_centroids is None and centroids is not None:
            host_centroids = jax.device_put(centroids[0], cpu_dev)

        test_embeddings_list.append(embeddings.reshape(-1, embeddings.shape[-1])[:real_n])
        test_linear_list.append(embs_linear.reshape(-1, embs_linear.shape[-1])[:real_n])
        test_labels_list.append(labels_host.reshape(-1))

    all_metrics: dict[str, float] = {}

    with jax.default_device(cpu_dev):
        test_embeddings = jnp.concatenate(test_embeddings_list, axis=0)
        test_linear = jnp.concatenate(test_linear_list, axis=0)
        test_labels = jnp.concatenate(test_labels_list, axis=0)
        del test_embeddings_list, test_linear_list, test_labels_list

        mean_norm = float(jnp.mean(jnp.linalg.norm(test_embeddings, axis=-1)))
        all_metrics[f"Evals/{eval_name} Embedding Norm (Test)"] = mean_norm
        print(f"{eval_name} Test Embedding L2 Norm: {mean_norm:.4f}", flush=True)

        if (
            host_centroids is not None
            and host_centroids.shape[0] == config.num_classes
            and test_linear.shape[-1] == host_centroids.shape[-1]
        ):
            cent_acc = float(
                (
                    jnp.argmax(-get_sq_dist(test_linear, host_centroids), axis=-1)
                    == test_labels
                ).mean()
            )
            print(
                f"{eval_name} Online Centroid Probe Accuracy (Test): {cent_acc:.4f}",
                flush=True,
            )
            all_metrics[f"Evals/{eval_name} Online Centroid Accuracy (Test)"] = cent_acc
        del test_linear

        if config.eval_against in ["test", "both"]:
            test_metrics = {}
            ks_req = [int(k) for k in config.eval_ks]
            q_test, g_test = _prepare_knn_pair(
                test_embeddings,
                test_embeddings,
                whitening=eff_whitening,
                zca_reg=zca_reg,
                zca_power=zca_power,
                cpu_dev=cpu_dev,
            )
            acc_map = calculate_knn_accuracies(
                q_test,
                g_test,
                test_labels,
                num_classes=config.num_classes,
                ks=ks_req,
                chunk_size=config.knn_chunk_size,
                metric=knn_metric,
                weighting=knn_weighting,
                temperature=knn_temperature,
            )
            for k in ks_req:
                accuracy = acc_map[k]
                print(
                    f"{eval_name} k-NN (k={k}) Accuracy (Test/Test): {accuracy:.4f}",
                    flush=True,
                )
                test_metrics[f"Evals/{eval_name} k-NN (k={k}) Accuracy (Test/Test)"] = (
                    float(accuracy)
                )
            del q_test, g_test
            all_metrics.update(test_metrics)
            log_metrics(test_metrics, step=config.epochs)

    if config.eval_against in ["train", "both"]:
        train_ds = load_dataset(
            split="train",
            dataset=config.dataset,
            img_size=config.img_size,
            base_size=config.base_size,
            batch_size=target_bs,
            augs=None,
            center_crop=center_crop_train,
            shuffle=False,
            drop_remainder=False,
            use_bbox_crop=bool(getattr(config, "use_bbox_crop", True)),
        )
        try:
            ds_len = int(len(train_ds))
        except TypeError:
            ds_len = 0
        if ds_len > 0:
            est_rows = (min(ds_len, max_batches) if max_batches > 0 else ds_len) * target_bs
        else:
            ds_name = str(getattr(config, "dataset", ""))
            known_n = {
                "ILSVRC/imagenet-1k": 1281167,
                "uoft-cs/cifar10": 50000,
                "uoft-cs/cifar100": 50000,
                "bentrevett/caltech-ucsd-birds-200-2011": 5994,
            }.get(ds_name, 0)
            est_rows = (
                min(known_n, max_batches * target_bs)
                if (max_batches > 0 and known_n > 0)
                else known_n
            )

        train_buf: np.ndarray | None = None
        cur_rows = 0
        train_labels_list = []

        for i, batch in enumerate(get_np_dataset(train_ds)):
            if max_batches > 0 and i >= max_batches:
                break
            if i % 200 == 0:
                print(f"{eval_name}: embedding train batch {i} ...", flush=True)
            raw_imgs = np.asarray(batch["images"])
            raw_lbls = np.asarray(batch["label"]).reshape(-1)
            real_n = int(raw_imgs.shape[0])
            if real_n <= 0:
                continue
            if real_n < target_bs:
                pad_n = target_bs - real_n
                raw_imgs = np.concatenate(
                    [raw_imgs, np.broadcast_to(raw_imgs[-1:], (pad_n, *raw_imgs.shape[1:]))],
                    axis=0,
                )
                lbls_padded = np.concatenate(
                    [raw_lbls, np.broadcast_to(raw_lbls[-1:], (pad_n,))], axis=0
                )
            else:
                lbls_padded = raw_lbls
            batch_size_per_device = target_bs // n_dev
            images = raw_imgs.reshape(
                (n_dev, batch_size_per_device, *raw_imgs.shape[1:])
            )
            labels = lbls_padded.reshape((n_dev, batch_size_per_device))

            if use_nblocks:
                embeddings = test_step_nblocks(
                    params, batch_stats, images, model.apply, n_last_blocks
                )
            else:
                embeddings, _embs_linear, _logits, _centroids = test_step_ssl(
                    params, batch_stats, images, labels, model.apply
                )
            batch_np = np.asarray(jax.device_get(embeddings), dtype=np.float32).reshape(
                -1, int(embeddings.shape[-1])
            )[:real_n]
            feat_d = int(batch_np.shape[1])
            if train_buf is None:
                cap_rows = max(
                    real_n,
                    est_rows
                    if est_rows > 0
                    else (max_batches * target_bs if max_batches > 0 else real_n * 8),
                )
                train_buf = np.empty((cap_rows, feat_d), dtype=np.float32)
            elif cur_rows + real_n > int(train_buf.shape[0]):
                new_cap = max(cur_rows + real_n, int(train_buf.shape[0] * 1.25) + target_bs)
                grown = np.empty((new_cap, feat_d), dtype=np.float32)
                grown[:cur_rows] = train_buf[:cur_rows]
                del train_buf
                train_buf = grown
            train_buf[cur_rows : cur_rows + real_n] = batch_np
            cur_rows += real_n
            train_labels_list.append(np.asarray(raw_lbls, dtype=np.int32))
            del batch_np

        del train_ds, params, batch_stats, model
        jax.clear_caches()
        trim_host_malloc()

        train_embeddings = (
            train_buf[:cur_rows]
            if train_buf is not None
            else np.empty((0, int(test_embeddings.shape[-1])), dtype=np.float32)
        )
        train_labels = (
            np.concatenate(train_labels_list, axis=0).reshape(-1)
            if train_labels_list
            else np.empty((0,), dtype=np.int32)
        )
        del train_labels_list

        with jax.default_device(cpu_dev):

            train_metrics = {}
            ks_req = [int(k) for k in config.eval_ks]
            q_train, g_train = _prepare_knn_pair(
                test_embeddings,
                train_embeddings,
                whitening=eff_whitening,
                zca_reg=zca_reg,
                zca_power=zca_power,
                cpu_dev=cpu_dev,
            )
            acc_map = calculate_knn_accuracies(
                q_train,
                g_train,
                test_labels,
                train_labels,
                num_classes=config.num_classes,
                ks=ks_req,
                chunk_size=config.knn_chunk_size,
                metric=knn_metric,
                weighting=knn_weighting,
                temperature=knn_temperature,
            )
            del q_train, g_train
            for k in ks_req:
                accuracy = acc_map[k]
                print(
                    f"{eval_name} k-NN (k={k}) Accuracy (Train/Test): {accuracy:.4f}",
                    flush=True,
                )
                train_metrics[
                    f"Evals/{eval_name} k-NN (k={k}) Accuracy (Train/Test)"
                ] = float(accuracy)

            if do_eval_ncm:
                for ncm_mode in ("raw", "zscore", "simpleshot", "zca"):
                    ncm_res = evaluate_nearest_class_mean(
                        train_embeddings,
                        train_labels,
                        test_embeddings,
                        test_labels,
                        num_classes=config.num_classes,
                        mode=ncm_mode,
                        zca_reg=zca_reg,
                        zca_power=zca_power,
                    )
                    print(
                        f"{eval_name} NCM ({ncm_mode}) Accuracy (Train/Test): {ncm_res['top1']:.4f}",
                        flush=True,
                    )
                    train_metrics[
                        f"Evals/{eval_name} NCM ({ncm_mode}) Accuracy (Train/Test)"
                    ] = float(ncm_res["top1"])

            all_metrics.update(train_metrics)
            log_metrics(train_metrics, step=config.epochs)
        del train_embeddings, train_buf, train_labels
        trim_host_malloc()
    else:
        del params, batch_stats, model
        jax.clear_caches()
        trim_host_malloc()

    if getattr(config, "labels", None) is None or config.num_classes != len(
        config.labels
    ):
        print(f"{eval_name}: skipping PCA plot (no named classes).", flush=True)
        return all_metrics

    output_dir = os.path.join(config.output_dir, eval_name)
    os.makedirs(output_dir, exist_ok=True)
    plot_pca_embs(
        test_embeddings, test_labels, config.labels, output_dir + "/", animate=True
    )

    img_obj = make_image(
        os.path.join(output_dir, "pca_plot.png"),
        caption=f"PCA Plot of {eval_name} Embeddings, Colored by Class",
    )
    vid_obj = make_video(
        os.path.join(output_dir, "pca_rotation.mp4"),
        caption=f"Animation of PCA of {eval_name} Embeddings, Colored by Class",
        fps=15,
        format="mp4",
    )
    if img_obj is not None:
        log_metrics({f"{eval_name}_image": img_obj}, step=config.epochs)
    if vid_obj is not None:
        log_metrics({f"{eval_name}_video": vid_obj}, step=config.epochs)

    return all_metrics
