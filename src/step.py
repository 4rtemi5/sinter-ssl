# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""SPMD augmentation, forward/backward step, multi-GPU pmean, and Sinter-SSL update_step."""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import optax

from src.augmentations import (
    batched_augment,
    batched_augment_multicrop,
    normalize,
)
from src.barron_softmax import barron_cross_entropy
from src.loss import (
    ClsSslLossOptions,
    SoftSslLossOptions,
    compute_cls_ssl_loss,
    compute_roi_patch_align_loss,
    compute_soft_ssl_loss,
    get_sq_dist,
)
from src.training_utils import (
    pin_encoder_norm_affine,
    ssl_and_probe_global_norms,
    standardize_kernels,
)


class SpikeGuardTrip(Exception):
    """Raised when the spike guard's consecutive-skip circuit breaker trips."""


def spike_breaker_tripped(consecutive_skips: int, max_consecutive: int) -> bool:
    """Trip when ``consecutive_skips > max_consecutive`` (0 disables)."""
    return max_consecutive > 0 and consecutive_skips > max_consecutive


def effective_image_variants(config) -> int:
    if config.multi_crop:
        return int(config.n_global_crops) + int(config.n_local_crops)
    return int(config.image_variants)


def loss_options_from_config(config) -> SoftSslLossOptions:
    """Validate config and construct immutable ``SoftSslLossOptions`` for JIT/pmap."""
    mag_gate_mode = str(config.mag_gate_mode)
    if mag_gate_mode not in ("legacy", "maxent", "maxent_half", "none"):
        raise ValueError(
            f"mag_gate_mode must be legacy|maxent|maxent_half|none, got {mag_gate_mode!r}."
        )
    if mag_gate_mode in ("maxent", "maxent_half"):
        if float(config.mag_gate_z0) <= 0.0:
            raise ValueError(
                f"mag_gate_z0 must be > 0 for mag_gate_mode={mag_gate_mode!r}."
            )
        if float(config.mag_gate_width) <= 0.0:
            raise ValueError(
                f"mag_gate_width must be > 0 for mag_gate_mode={mag_gate_mode!r}."
            )
    mag_gate_cmax = float(getattr(config, "mag_gate_cmax", 0.5))
    if mag_gate_mode == "maxent_half" and not (0.0 < mag_gate_cmax <= 1.0):
        raise ValueError(
            f"mag_gate_cmax must be in (0, 1] for mag_gate_mode='maxent_half', got {mag_gate_cmax}."
        )
    pos_scale_mode = str(getattr(config, "pos_scale_mode", "inv_m"))
    if pos_scale_mode not in ("legacy", "inv_m", "inv_m_view", "m2_matched"):
        raise ValueError(
            f"pos_scale_mode must be legacy|inv_m|inv_m_view|m2_matched, got {pos_scale_mode!r}."
        )

    use_cls = bool(getattr(config, "use_cls_token", True))
    cls_w = float(getattr(config, "cls_loss_weight", 0.0))
    cls_sharp_temp = float(getattr(config, "cls_sharp_temp", 0.25))
    cls_repel_gamma = float(getattr(config, "cls_repel_gamma", 2.0))
    cls_repel_qcap = float(getattr(config, "cls_repel_quantile_cap", 0.10))
    if cls_w < 0.0:
        raise ValueError(f"cls_loss_weight must be >= 0, got {cls_w}.")
    if cls_w > 0.0:
        if not use_cls:
            raise ValueError("cls_loss_weight > 0 requires use_cls_token=True.")
        if cls_sharp_temp <= 0.0:
            raise ValueError(f"cls_sharp_temp must be > 0, got {cls_sharp_temp}.")
        if cls_repel_gamma < 0.0:
            raise ValueError(f"cls_repel_gamma must be >= 0, got {cls_repel_gamma}.")
        if not (0.0 < cls_repel_qcap < 1.0):
            raise ValueError(
                f"cls_repel_quantile_cap must be in (0, 1), got {cls_repel_qcap}."
            )

    roi_align_w = float(getattr(config, "roi_align_weight", 0.0) or 0.0)
    if roi_align_w < 0.0:
        raise ValueError(f"roi_align_weight must be >= 0, got {roi_align_w}.")
    if roi_align_w > 0.0:
        if not bool(config.multi_crop):
            raise ValueError("roi_align_weight > 0 requires multi_crop=True.")
        if int(config.n_global_crops) < 1 or int(config.n_local_crops) < 1:
            raise ValueError(
                "roi_align_weight > 0 requires n_global_crops >= 1 and n_local_crops >= 1."
            )

    return SoftSslLossOptions(
        pos_scale=float(config.pos_scale),
        pos_scale_mode=pos_scale_mode,
        center_loss_weight=float(config.center_loss_weight),
        spike_guard_factor=float(config.spike_guard_factor),
        loss_chunk_size=int(config.loss_chunk_size),
        encoder_seq_chunk=int(config.encoder_seq_chunk),
        multi_crop=bool(config.multi_crop),
        n_global_crops=int(config.n_global_crops),
        n_local_crops=int(config.n_local_crops),
        local_crop_size=int(config.local_crop_size),
        crop_area_weighting=bool(getattr(config, "crop_area_weighting", True)),
        vit_patch_size=int(config.vit_patch_size),
        mag_gate_mode=mag_gate_mode,
        mag_gate_z0=float(config.mag_gate_z0),
        mag_gate_width=float(config.mag_gate_width),
        mag_gate_cmax=mag_gate_cmax,
        ssl_bce_mode=str(getattr(config, "ssl_bce_mode", "barron")),
        probe_ce_mode=str(getattr(config, "probe_ce_mode", "barron")),
        use_cls_token=use_cls,
        cls_loss_weight=cls_w,
        cls_sharp_temp=cls_sharp_temp,
        cls_use_local_temp=bool(getattr(config, "cls_use_local_temp", True)),
        cls_repel_shield=bool(getattr(config, "cls_repel_shield", True)),
        cls_repel_gamma=cls_repel_gamma,
        cls_repel_quantile_cap=cls_repel_qcap,
        cls_area_weight_pos=bool(getattr(config, "cls_area_weight_pos", True)),
        cls_center_loss_weight=float(
            getattr(config, "cls_center_loss_weight", config.center_loss_weight)
        ),
        cls_loo_pos=bool(getattr(config, "cls_loo_pos", True)),
        roi_align_weight=roi_align_w,
        ws_self_attention=bool(getattr(config, "ws_self_attention", True)),
    )


def _encode_microbatched(
    model_apply_fn,
    variables,
    imgs_flat,
    n_seqs: int,
    enc_rng,
    max_chunk: int,
    dp_kwargs: dict,
):
    """Run ``encode_tokens`` directly or via checkpointed micro-batch ``lax.scan``."""
    if 0 < max_chunk < n_seqs:
        n_chunks = (n_seqs + max_chunk - 1) // max_chunk
        eff_chunk = (
            max_chunk
            if n_seqs % max_chunk == 0
            else (n_seqs + n_chunks - 1) // n_chunks
        )
        pad = n_chunks * eff_chunk - n_seqs
        imgs_padded = (
            jnp.pad(imgs_flat, ((0, pad), (0, 0), (0, 0), (0, 0)))
            if pad > 0
            else imgs_flat
        )
        imgs_mb = imgs_padded.reshape(n_chunks, eff_chunk, *imgs_flat.shape[1:])
        rngs_mb = jax.random.split(enc_rng, n_chunks)

        def _encode_mb(_, xs):
            img_mb, rng_mb = xs

            def _fwd(img_in):
                return model_apply_fn(
                    variables,
                    img_in,
                    train=True,
                    rngs={"dropout": rng_mb},
                    method="encode_tokens",
                    **dp_kwargs,
                )

            return None, jax.checkpoint(_fwd)(img_mb)

        _, (tokens_scan, pre_scan) = jax.lax.scan(
            _encode_mb, None, (imgs_mb, rngs_mb)
        )
        tokens_out = tokens_scan.reshape(
            n_chunks * eff_chunk, *tokens_scan.shape[2:]
        )
        if pad > 0:
            tokens_out = tokens_out[:n_seqs]
        if pre_scan is not None:
            pre_out = pre_scan.reshape(n_chunks * eff_chunk, *pre_scan.shape[2:])
            if pad > 0:
                pre_out = pre_out[:n_seqs]
        else:
            pre_out = None
        return tokens_out, pre_out

    return model_apply_fn(
        variables,
        imgs_flat,
        train=True,
        rngs={"dropout": enc_rng},
        method="encode_tokens",
        **dp_kwargs,
    )


def loss_and_grad_fn(
    model_apply_fn,
    params,
    batch_stats,
    images,
    labels,
    dropout_rng,
    loss_options: SoftSslLossOptions,
    crop_areas=None,
    crop_boxes=None,
    drop_path_scale=None,
    roi_scale=None,
    *,
    _return_centroid_acc: bool = False,
):
    """Evaluate complete Sinter-SSL objective: ``L_spatial + w_cls L_CLS + w_roi s(t) L_RoI + L_probe``."""
    variables = {"params": params, "batch_stats": batch_stats}
    seq_chunk = int(loss_options.encoder_seq_chunk)
    cls_active = bool(loss_options.use_cls_token) and float(loss_options.cls_loss_weight) > 0.0
    roi_active = bool(loss_options.multi_crop) and float(loss_options.roi_align_weight) > 0.0
    dp_kwargs = {"drop_path_scale": drop_path_scale} if drop_path_scale is not None else {}

    cls_tokens_src = None
    roi_g_src = None
    roi_l_src = None

    if loss_options.multi_crop:
        images_g, images_l = images
        bs, n_g = images_g.shape[0], images_g.shape[1]
        n_l = images_l.shape[1]
        n = n_g + n_l
        hg, hl = images_g.shape[2], images_l.shape[2]
        c = images_g.shape[-1]
        enc_rng_g, enc_rng_l = jax.random.split(dropout_rng)
        patch_mc = max(1, int(loss_options.vit_patch_size))
        tok_g = max(1, (hg // patch_mc) * (hg // patch_mc))
        tok_l = max(1, (hl // patch_mc) * (hl // patch_mc))
        chunk_g = seq_chunk
        chunk_l = seq_chunk * max(1, tok_g // tok_l) if seq_chunk > 0 else 0

        tokens_g, pre_g = _encode_microbatched(
            model_apply_fn,
            variables,
            images_g.reshape(bs * n_g, hg, hg, c),
            bs * n_g,
            enc_rng_g,
            chunk_g,
            dp_kwargs,
        )
        tokens_l, pre_l = _encode_microbatched(
            model_apply_fn,
            variables,
            images_l.reshape(bs * n_l, hl, hl, c),
            bs * n_l,
            enc_rng_l,
            chunk_l,
            dp_kwargs,
        )

        if cls_active:
            cls_tokens_src = jnp.concatenate(
                [
                    tokens_g[:, 0, :].reshape(bs, n_g, -1),
                    tokens_l[:, 0, :].reshape(bs, n_l, -1),
                ],
                axis=1,
            ).reshape(bs * n, -1)

        if roi_active:
            g_p_roi = tokens_g[:, 1:, :] if loss_options.use_cls_token else tokens_g
            l_p_roi = tokens_l[:, 1:, :] if loss_options.use_cls_token else tokens_l
            # Detach Transformer/encoder_norm affine parameters on the RoI path so
            # certainty pooling retains 100% ownership of spatial radial saliency (Section 3.5.2).
            enc_norm_p = params.get("Transformer", {}).get("encoder_norm", {})
            if isinstance(enc_norm_p, dict) and "scale" in enc_norm_p:
                en_s = enc_norm_p["scale"].astype(jnp.float32)
                en_b = enc_norm_p.get("bias", jnp.zeros_like(en_s)).astype(jnp.float32)
                en_s_sg = jax.lax.stop_gradient(en_s)
                en_b_sg = jax.lax.stop_gradient(en_b)
                safe_s = jnp.where(jnp.abs(en_s) > 1e-6, en_s, jnp.ones_like(en_s))
                u_l_roi = (l_p_roi.astype(jnp.float32) - en_b) / safe_s
                l_p_roi = (u_l_roi * en_s_sg + en_b_sg).astype(l_p_roi.dtype)
            roi_g_src = g_p_roi.reshape(bs, n_g, g_p_roi.shape[1], g_p_roi.shape[2])
            roi_l_src = l_p_roi.reshape(bs, n_l, l_p_roi.shape[1], l_p_roi.shape[2])

        pooled_g, rep_g, _ = model_apply_fn(
            variables, tokens_g, pre_g, method="pool_tokens"
        )
        pooled_l, rep_l, _ = model_apply_fn(
            variables, tokens_l, pre_l, method="pool_tokens"
        )
        pooled = jnp.concatenate(
            [pooled_g.reshape(bs, n_g, -1), pooled_l.reshape(bs, n_l, -1)],
            axis=1,
        ).reshape(bs * n, -1)
        rep = jnp.concatenate(
            [rep_g.reshape(bs, n_g, -1), rep_l.reshape(bs, n_l, -1)], axis=1
        ).reshape(bs * n, -1)
        (_, linear_embeddings, logits, centroids), updated_variables = model_apply_fn(
            variables,
            pooled,
            rep,
            None,
            train=True,
            mutable=["batch_stats"],
            method="heads_from_pooled",
        )
    else:
        bs, n, h, w, c = jnp.shape(images)
        images_flat = jnp.reshape(images, (bs * n, h, w, c))
        tokens, x_prenorm = _encode_microbatched(
            model_apply_fn,
            variables,
            images_flat,
            bs * n,
            dropout_rng,
            seq_chunk,
            dp_kwargs,
        )
        if cls_active:
            cls_tokens_src = tokens[:, 0, :]
        (_, linear_embeddings, logits, centroids), updated_variables = model_apply_fn(
            variables,
            tokens,
            x_prenorm,
            train=True,
            mutable=["batch_stats"],
            rngs={"dropout": dropout_rng},
            method="head_forward",
        )

    cls_logits = None
    if cls_active and cls_tokens_src is not None:
        cls_in_vars = {
            "params": params,
            "batch_stats": updated_variables["batch_stats"],
        }
        cls_logits, updated_variables = model_apply_fn(
            cls_in_vars,
            cls_tokens_src,
            train=True,
            mutable=["batch_stats"],
            method="cls_head_forward",
        )

    updated_batch_stats = updated_variables["batch_stats"]
    emb_dims = logits.shape[-1]

    global_linear_embeddings = (
        jax.lax.all_gather(linear_embeddings, axis_name="batch")
        .reshape(-1, n, linear_embeddings.shape[-1])
        .astype(jnp.float32)
    )
    global_logits = (
        jax.lax.all_gather(logits, axis_name="batch")
        .reshape(-1, n, emb_dims)
        .astype(jnp.float32)
    )
    global_labels = jax.lax.all_gather(labels, axis_name="batch").reshape(-1, n)
    centroids = centroids.astype(jnp.float32)

    gathered_crop_areas = None
    if crop_areas is not None and (
        loss_options.crop_area_weighting
        or (cls_active and loss_options.cls_area_weight_pos)
    ):
        gathered_crop_areas = (
            jax.lax.all_gather(crop_areas, axis_name="batch")
            .reshape(-1, n)
            .astype(jnp.float32)
        )
    global_crop_areas = (
        gathered_crop_areas if loss_options.crop_area_weighting else None
    )

    # 1. Primary Spatial Grain Sintering Loss (L_spatial)
    self_supervised_loss, metrics = compute_soft_ssl_loss(
        global_logits,
        options=loss_options,
        view_area=global_crop_areas,
    )

    # 2. Directional [CLS] Leave-One-Out Global Sintering Loss (w_cls * L_CLS)
    if cls_active and cls_logits is not None:
        global_cls_logits = (
            jax.lax.all_gather(cls_logits, axis_name="batch")
            .reshape(-1, n, emb_dims)
            .astype(jnp.float32)
        )
        cls_n_glob = (
            int(loss_options.n_global_crops) if loss_options.multi_crop else n
        )
        cls_opts = ClsSslLossOptions(
            n_global_crops=cls_n_glob,
            sharp_temp=loss_options.cls_sharp_temp,
            use_local_temp=loss_options.cls_use_local_temp,
            repel_shield=loss_options.cls_repel_shield,
            repel_gamma=loss_options.cls_repel_gamma,
            repel_quantile_cap=loss_options.cls_repel_quantile_cap,
            area_weight_pos=loss_options.cls_area_weight_pos,
            loo_pos=loss_options.cls_loo_pos,
            center_loss_weight=loss_options.cls_center_loss_weight,
            mag_gate_mode=loss_options.mag_gate_mode,
            mag_gate_z0=loss_options.mag_gate_z0,
            mag_gate_width=loss_options.mag_gate_width,
            mag_gate_cmax=loss_options.mag_gate_cmax,
            ssl_bce_mode=loss_options.ssl_bce_mode,
            crop_area_weighting=loss_options.crop_area_weighting,
            loss_chunk_size=loss_options.loss_chunk_size,
        )
        loss_cls, metrics_cls = compute_cls_ssl_loss(
            global_cls_logits,
            options=cls_opts,
            view_area=gathered_crop_areas,
        )
        metrics["loss_patch_total"] = self_supervised_loss
        metrics.update(metrics_cls)
        self_supervised_loss = (
            self_supervised_loss + float(loss_options.cls_loss_weight) * loss_cls
        )

    # 3. LayerNorm-Detached Zero-Radial-Force Tangent RoI Correspondence (w_roi * s(t) * L_RoI)
    if roi_active:
        if crop_boxes is None:
            raise ValueError("roi_align_weight > 0 requires crop_boxes.")
        if roi_g_src is not None and roi_l_src is not None:
            loss_roi, metrics_roi = compute_roi_patch_align_loss(
                roi_g_src,
                roi_l_src,
                None,
                crop_boxes,
                predictor_fn=lambda pl_c: model_apply_fn(
                    {"params": params, "batch_stats": updated_batch_stats},
                    pl_c,
                    method="roi_predictor_forward",
                ),
                batch_chunk_size=64,
                pmap_axis_name="batch",
                roi_scale=1.0 if roi_scale is None else roi_scale,
            )
            metrics["loss_pre_roi"] = self_supervised_loss
            metrics.update(metrics_roi)
            self_supervised_loss = (
                self_supervised_loss + float(loss_options.roi_align_weight) * loss_roi
            )

    # 4. Stop-Gradient Detached Online Supervised Centroid Monitor (zero gradient into backbone)
    probe_logits = -get_sq_dist(
        jnp.reshape(
            global_linear_embeddings, (-1, global_linear_embeddings.shape[-1])
        ),
        centroids,
    )
    flat_labels = global_labels.reshape(-1)
    valid_labels = flat_labels >= 0
    safe_labels = jnp.maximum(flat_labels, 0)

    if loss_options.probe_ce_mode == "barron":
        per_ex_ce = barron_cross_entropy(probe_logits, safe_labels)
    elif loss_options.probe_ce_mode == "standard":
        per_ex_ce = optax.losses.softmax_cross_entropy_with_integer_labels(
            probe_logits, safe_labels, axis=-1
        )
    else:
        raise ValueError(
            f"probe_ce_mode={loss_options.probe_ce_mode!r} not in ('barron', 'standard')."
        )

    if global_crop_areas is not None:
        flat_areas = jnp.clip(global_crop_areas.reshape(-1), min=1e-4)
        valid_w = jnp.where(valid_labels, flat_areas, 0.0)
        supervised_loss = jnp.sum(valid_w * per_ex_ce) / jnp.maximum(
            jnp.sum(valid_w), 1e-8
        )
    else:
        supervised_loss = (
            jnp.where(valid_labels, per_ex_ce, 0.0).sum()
            / jnp.maximum(valid_labels.sum(), 1.0)
        )

    loss = self_supervised_loss + supervised_loss
    metrics["loss_supervised"] = supervised_loss
    metrics["loss_total"] = loss

    if _return_centroid_acc:
        preds = jnp.argmax(probe_logits, axis=-1)
        correct = (preds == flat_labels).astype(jnp.float32)
        centroid_acc = jnp.where(valid_labels, correct, 0.0).sum() / jnp.maximum(
            valid_labels.sum(), 1.0
        )
        return loss, (None, None, centroid_acc, updated_batch_stats, metrics)

    return loss, (
        global_linear_embeddings,
        global_labels,
        centroids,
        updated_batch_stats,
        metrics,
    )


@partial(jax.pmap, static_broadcasted_argnums=[3, 4, 5, 6, 7, 9, 10])
def _pmap_augment_and_prepare_impl(
    images,
    labels,
    key,
    augs,
    image_variants,
    img_size,
    aug_chunk_size,
    out_dtype,
    valid_hw,
    return_crop_areas,
    return_crop_boxes,
):
    aug_out = batched_augment(
        images,
        key,
        augs,
        image_variants,
        img_size,
        aug_chunk_size,
        out_dtype,
        valid_hw=valid_hw,
        return_crop_areas=return_crop_areas,
        return_crop_boxes=return_crop_boxes,
    )
    if return_crop_areas and return_crop_boxes:
        images, areas, boxes = aug_out
    elif return_crop_areas:
        images, areas = aug_out
        boxes = None
    elif return_crop_boxes:
        images, boxes = aug_out
        areas = None
    else:
        images, areas, boxes = aug_out, None, None
    if out_dtype is None:
        images = normalize(images)
    labels = jnp.repeat(labels[:, None], image_variants, axis=1)
    if return_crop_areas and return_crop_boxes:
        return images, labels, areas, boxes
    if return_crop_areas:
        return images, labels, areas
    if return_crop_boxes:
        return images, labels, boxes
    return images, labels


def pmap_augment_and_prepare(
    images,
    labels,
    key,
    augs,
    image_variants,
    img_size,
    aug_chunk_size=0,
    out_dtype=None,
    valid_hw=None,
    return_crop_areas=False,
    return_crop_boxes=False,
):
    return _pmap_augment_and_prepare_impl(
        images,
        labels,
        key,
        augs,
        image_variants,
        img_size,
        aug_chunk_size,
        out_dtype,
        valid_hw,
        bool(return_crop_areas),
        bool(return_crop_boxes),
    )


@partial(
    jax.pmap,
    static_broadcasted_argnums=[3, 4, 5, 6, 7, 8, 9, 11, 12],
)
def _pmap_augment_and_prepare_mcrop_impl(
    images,
    labels,
    key,
    augs,
    n_global,
    n_local,
    img_size,
    local_size,
    aug_chunk_size,
    out_dtype,
    valid_hw,
    return_crop_areas,
    return_crop_boxes,
):
    aug_out = batched_augment_multicrop(
        images,
        key,
        augs,
        n_global,
        n_local,
        img_size,
        local_size,
        aug_chunk_size,
        out_dtype,
        valid_hw=valid_hw,
        return_crop_areas=return_crop_areas,
        return_crop_boxes=return_crop_boxes,
    )
    if return_crop_areas and return_crop_boxes:
        (images_g, images_l), areas, boxes = aug_out
    elif return_crop_areas:
        (images_g, images_l), areas = aug_out
        boxes = None
    elif return_crop_boxes:
        (images_g, images_l), boxes = aug_out
        areas = None
    else:
        images_g, images_l = aug_out
        areas, boxes = None, None
    if out_dtype is None:
        images_g = normalize(images_g)
        images_l = normalize(images_l)
    labels = jnp.repeat(labels[:, None], n_global + n_local, axis=1)
    if return_crop_areas and return_crop_boxes:
        return (images_g, images_l), labels, areas, boxes
    if return_crop_areas:
        return (images_g, images_l), labels, areas
    if return_crop_boxes:
        return (images_g, images_l), labels, boxes
    return (images_g, images_l), labels


def pmap_augment_and_prepare_mcrop(
    images,
    labels,
    key,
    augs,
    n_global,
    n_local,
    img_size,
    local_size,
    aug_chunk_size=0,
    out_dtype=None,
    valid_hw=None,
    return_crop_areas=False,
    return_crop_boxes=False,
):
    return _pmap_augment_and_prepare_mcrop_impl(
        images,
        labels,
        key,
        augs,
        n_global,
        n_local,
        img_size,
        local_size,
        aug_chunk_size,
        out_dtype,
        valid_hw,
        bool(return_crop_areas),
        bool(return_crop_boxes),
    )


@partial(
    jax.pmap,
    static_broadcasted_argnums=[0, 5, 12, 13, 15],
    donate_argnums=(1, 2, 3, 4, 6, 7),
    axis_name="batch",
)
def update_step(
    model_apply_fn,
    params,
    batch_stats,
    ema_params,
    ema_batch_stats,
    optimizer_obj,
    opt_state,
    loss_scale,
    images,
    labels,
    dropout_rng,
    ema_decay,
    do_kernel_standardization,
    loss_options,
    loss_ref=None,
    do_pin_encoder_norm=True,
    crop_areas=None,
    crop_boxes=None,
    drop_path_scale=None,
    roi_scale=None,
):
    def scaled_loss_fn(p, s_bs):
        loss, aux = loss_and_grad_fn(
            model_apply_fn,
            p,
            s_bs,
            images,
            labels,
            dropout_rng,
            loss_options,
            crop_areas=crop_areas,
            crop_boxes=crop_boxes,
            drop_path_scale=drop_path_scale,
            roi_scale=roi_scale,
            _return_centroid_acc=True,
        )
        return loss_scale.scale_loss(loss), aux

    (
        (scaled_loss_val, (_, _, centroid_acc, updated_batch_stats, metrics)),
        grads,
    ) = jax.value_and_grad(scaled_loss_fn, has_aux=True, argnums=0)(
        params, batch_stats
    )

    grads = loss_scale.unscale_grads(grads)
    loss = loss_scale.unscale_loss(scaled_loss_val)

    # Exact multi-GPU gradient normalization: all_gather backward sums cotangents
    # across D devices, so pmean cancels the factor of D identically for all D >= 1.
    grads = jax.lax.pmean(grads, "batch")
    loss_val = jax.lax.pmean(loss, "batch")

    grad_finite = jnp.all(
        jnp.array([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)])
    )
    is_valid_step = jax.lax.pmin(grad_finite.astype(jnp.int32), axis_name="batch")

    spike_skip = jnp.zeros((), dtype=jnp.int32)
    new_loss_ref = loss_ref
    if loss_options.spike_guard_factor > 0.0 and loss_ref is not None:
        ref_ready = loss_ref >= 0.0
        spike = ref_ready & (
            loss_val > loss_options.spike_guard_factor * jnp.maximum(loss_ref, 1e-8)
        )
        spike_skip = spike.astype(jnp.int32)
        is_valid_step = jax.lax.pmin(
            jnp.logical_and(grad_finite, spike_skip == 0).astype(jnp.int32),
            axis_name="batch",
        )
        new_loss_ref = jnp.where(
            is_valid_step > 0,
            jnp.where(ref_ready, 0.998 * loss_ref + 0.002 * loss_val, loss_val),
            loss_ref,
        )

    def skip_update(args):
        curr_params, curr_opt_state, _curr_grads = args
        return curr_params, curr_opt_state

    def perform_update(args):
        curr_params, curr_opt_state, curr_grads = args
        updates, new_opt_state = optimizer_obj.update(
            curr_grads, curr_opt_state, curr_params
        )
        new_params = optax.apply_updates(curr_params, updates)
        if do_kernel_standardization:
            new_params = standardize_kernels(
                new_params,
                ws_self_attention=bool(
                    getattr(loss_options, "ws_self_attention", True)
                ),
            )
        if do_pin_encoder_norm:
            new_params = pin_encoder_norm_affine(new_params)
        return new_params, new_opt_state

    new_params, new_opt_state = jax.lax.cond(
        is_valid_step,
        perform_update,
        skip_update,
        (params, opt_state, grads),
    )

    new_batch_stats = jax.lax.cond(
        is_valid_step > 0,
        lambda a: jax.lax.pmean(a[0], "batch"),
        lambda a: a[1],
        (updated_batch_stats, batch_stats),
    )
    new_loss_scale = loss_scale.update(is_valid_step)

    def _ema_update(args):
        p, bs, ep, ebs, decay = args

        def _blend(e, x):
            if not jnp.issubdtype(x.dtype, jnp.floating):
                return x
            return decay * e + (1.0 - decay) * x

        return jax.tree.map(_blend, ep, p), jax.tree.map(_blend, ebs, bs)

    def _ema_skip(args):
        _, _, ep, ebs, _ = args
        return ep, ebs

    new_ema_params, new_ema_batch_stats = jax.lax.cond(
        (is_valid_step > 0) & (ema_decay > 0.0),
        _ema_update,
        _ema_skip,
        (new_params, new_batch_stats, ema_params, ema_batch_stats, ema_decay),
    )

    ssl_g_norm, probe_g_norm = ssl_and_probe_global_norms(grads)
    img_src = images[0] if isinstance(images, tuple) else images
    metrics["input_std"] = jnp.std(img_src.astype(jnp.float32))
    metrics["spike_skip"] = spike_skip.astype(jnp.float32)
    metrics["grad_norm"] = optax.global_norm(grads)
    metrics["ssl_grad_norm"] = ssl_g_norm
    metrics["probe_grad_norm"] = probe_g_norm
    metrics = jax.tree_util.tree_map(
        lambda x: jax.lax.pmean(x, axis_name="batch"), metrics
    )

    return (
        new_params,
        new_batch_stats,
        new_ema_params,
        new_ema_batch_stats,
        new_opt_state,
        new_loss_scale,
        loss_val,
        centroid_acc,
        metrics,
        new_loss_ref,
    )
