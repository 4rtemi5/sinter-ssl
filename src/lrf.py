# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Learning-rate finder (exponential sweep) for Sinter-SSL runs."""

from __future__ import annotations

import json
import math
import os

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from flax.jax_utils import replicate
from tqdm import tqdm

from src.step import (
    effective_image_variants,
    loss_options_from_config,
    pmap_augment_and_prepare,
    pmap_augment_and_prepare_mcrop,
    update_step,
)
from src.tracking import finish_tracker, init_tracker, log_metrics, make_image
from src.trainer import init_training, replicate_and_shard_training_state


def make_lrf_schedule(start_lr, end_lr, num_steps):
    def schedule(count):
        factor = (end_lr / start_lr) ** (1.0 / max(num_steps, 1))
        return start_lr * (factor**count)

    return schedule


def run_lrf(config, min_lr=1e-4, max_lr=1e-2, num_steps=200):
    print(f"Starting Learning Rate Finder for {config.dataset} with config:")
    print(config)

    ds_tag = config.dataset.replace("/", "_")
    init_tracker(
        config,
        default_name=f"lrf-{ds_tag}-{config.arch}",
        config_dict={
            **(config.to_dict() if hasattr(config, "to_dict") else {}),
            "lrf_min_lr": float(min_lr),
            "lrf_max_lr": float(max_lr),
            "lrf_num_steps": int(num_steps),
        },
    )

    try:
        lrf_scheduler = make_lrf_schedule(min_lr, max_lr, num_steps)

        (
            train_ds,
            _test_ds,
            model,
            params,
            batch_stats,
            optimizer,
            opt_state,
            loss_scale,
            rng_key,
        ) = init_training(config, lr_scheduler_override=lrf_scheduler)

        (
            params,
            batch_stats,
            opt_state,
            loss_scale,
            rng_key,
        ) = replicate_and_shard_training_state(
            params, batch_stats, opt_state, loss_scale, rng_key
        )

        ema_params = jax.tree.map(lambda x: jnp.array(x), params)
        ema_batch_stats = jax.tree.map(lambda x: jnp.array(x), batch_stats)
        loss_ref = (
            replicate(jnp.array(-1.0, dtype=jnp.float32))
            if float(getattr(config, "spike_guard_factor", 0.0)) > 0.0
            else None
        )

        n_dev = jax.local_device_count()
        train_iter = iter(train_ds)
        loss_opts = loss_options_from_config(config)
        out_dtype = jnp.bfloat16 if config.compute_dtype == "bfloat16" else None
        cls_active = (
            bool(getattr(config, "use_cls_token", True))
            and float(getattr(config, "cls_loss_weight", 0.0)) > 0.0
        )
        cls_needs_areas = cls_active and bool(
            getattr(config, "cls_area_weight_pos", True)
        )
        need_crop_areas = (
            bool(getattr(config, "crop_area_weighting", True)) or cls_needs_areas
        )
        need_crop_boxes = (
            bool(config.multi_crop)
            and float(getattr(config, "roi_align_weight", 0.0) or 0.0) > 0.0
        )

        lrs = []
        losses = []
        best_loss = float("inf")
        smoothed_loss = 0.0
        beta = 0.98

        print("Running LRF steps...")
        for step in tqdm(range(num_steps)):
            try:
                batch = next(train_iter)
            except StopIteration:
                train_iter = iter(train_ds)
                batch = next(train_iter)

            images = batch["images"].numpy()
            labels = batch["label"].numpy()
            valid_hw = (
                batch["valid_hw"].numpy().reshape(
                    n_dev, images.shape[0] // n_dev, *batch["valid_hw"].shape[1:]
                )
                if "valid_hw" in batch
                else None
            )

            images = images.reshape(
                n_dev, images.shape[0] // n_dev, *images.shape[1:]
            )
            labels = labels.reshape(
                n_dev, labels.shape[0] // n_dev, *labels.shape[1:]
            )

            rng_key, aug_key, dropout_key = jax.random.split(rng_key, 3)
            aug_keys = jax.random.split(aug_key, n_dev)
            dropout_keys = jax.random.split(dropout_key, n_dev)

            crop_areas = None
            crop_boxes = None
            if config.multi_crop:
                aug_res = pmap_augment_and_prepare_mcrop(
                    images,
                    labels,
                    aug_keys,
                    config.augs,
                    config.n_global_crops,
                    config.n_local_crops,
                    config.img_size,
                    config.local_crop_size,
                    config.aug_chunk_size,
                    out_dtype,
                    valid_hw,
                    need_crop_areas,
                    need_crop_boxes,
                )
                if need_crop_areas and need_crop_boxes:
                    images, labels, crop_areas, crop_boxes = aug_res
                elif need_crop_areas:
                    images, labels, crop_areas = aug_res
                elif need_crop_boxes:
                    images, labels, crop_boxes = aug_res
                else:
                    images, labels = aug_res
            else:
                aug_res = pmap_augment_and_prepare(
                    images,
                    labels,
                    aug_keys,
                    config.augs,
                    effective_image_variants(config),
                    config.img_size,
                    config.aug_chunk_size,
                    out_dtype,
                    valid_hw,
                    need_crop_areas,
                )
                if need_crop_areas:
                    images, labels, crop_areas = aug_res
                else:
                    images, labels = aug_res

            ema_decay_t = (
                np.full(
                    n_dev,
                    min(config.ema_decay, (1.0 + step) / (10.0 + step)),
                    dtype=np.float32,
                )
                if config.ema_decay > 0.0
                else np.zeros(n_dev, dtype=np.float32)
            )

            (
                params,
                batch_stats,
                ema_params,
                ema_batch_stats,
                opt_state,
                loss_scale,
                loss_val,
                _centroid_accuracy,
                _step_metrics,
                loss_ref,
            ) = update_step(
                model.apply,
                params,
                batch_stats,
                ema_params,
                ema_batch_stats,
                optimizer,
                opt_state,
                loss_scale,
                images,
                labels,
                dropout_keys,
                ema_decay_t,
                config.kernel_standardization,
                loss_opts,
                loss_ref,
                config.pin_encoder_norm_affine,
                crop_areas,
                crop_boxes,
            )

            loss = float(loss_val[0])
            lr = float(lrf_scheduler(step))

            if math.isnan(loss) or math.isinf(loss):
                print(
                    f"Loss became non-finite ({loss}) at step {step} (lr={lr:.1e}). Stopping LRF."
                )
                break

            if step == 0:
                smoothed_loss = loss
                best_loss = loss
            else:
                smoothed_loss = beta * smoothed_loss + (1 - beta) * loss
                best_loss = min(best_loss, smoothed_loss)

            losses.append(smoothed_loss)
            lrs.append(lr)
            log_metrics(
                {
                    "lrf/lr": lr,
                    "lrf/loss": loss,
                    "lrf/smoothed_loss": smoothed_loss,
                    "lrf/best_loss": best_loss,
                },
                step=step,
            )

        lrf_dir = os.path.join(config.output_dir, "lrf")
        os.makedirs(lrf_dir, exist_ok=True)
        plt.figure(figsize=(10, 6))
        plt.plot(lrs, losses)
        plt.xscale("log")

        if len(losses) > 0:
            min_loss = min(losses)
            initial_loss = losses[0]
            loss_range = initial_loss - min_loss
            margin = max(loss_range * 0.1, 0.1)
            plt.ylim(bottom=min_loss - margin, top=initial_loss + margin)

        plt.xlabel("Learning Rate (log scale)")
        plt.ylabel("Smoothed Loss")
        plt.title(f"Learning Rate Finder - {config.arch} on {config.dataset}")
        plt.grid(True, which="both", ls="--", alpha=0.5)

        save_path = os.path.join(lrf_dir, f"lrf_{ds_tag}_{config.arch}.png")
        plt.savefig(save_path)
        plt.close()

        curve_img = make_image(
            save_path, caption=f"LRF Curve ({config.arch} on {config.dataset})"
        )
        if curve_img is not None:
            log_metrics({"lrf/curve": curve_img}, step=len(losses))

        json_path = save_path.replace(".png", ".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"lrs": lrs, "losses": losses}, f)

        if losses:
            min_i = min(range(len(losses)), key=lambda i: losses[i])
            print(
                f"LRF min smoothed loss at lr={lrs[min_i]:.3e} "
                f"(loss={losses[min_i]:.4f}, step {min_i}/{len(losses) - 1})"
            )
            if len(losses) >= 3:
                best_slope, best_slope_i = 0.0, 0
                for i in range(1, len(losses)):
                    dlog = math.log10(lrs[i]) - math.log10(lrs[i - 1])
                    if dlog == 0:
                        continue
                    slope = (losses[i] - losses[i - 1]) / dlog
                    if slope < best_slope:
                        best_slope, best_slope_i = slope, i
                print(
                    f"LRF steepest descent at lr={lrs[best_slope_i]:.3e} "
                    f"(dloss/dlog10lr={best_slope:.3f})"
                )
        print(f"LRF complete. Plot saved to {save_path} (raw curve: {json_path})")
        return {
            "lrs": lrs,
            "losses": losses,
            "json_path": json_path,
            "plot_path": save_path,
        }
    finally:
        finish_tracker()
