# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Tests for Sinter-SSL ViT architecture invariants, WS/LN pinning, optimizer guards, and update_step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.jax_utils import replicate

from src.base_config import Config
from src.step import loss_options_from_config, spike_breaker_tripped, update_step
from src.training_utils import (
    LossScale,
    adam_with_update_rms_clip,
    clip_ssl_and_probe_by_global_norm,
    pin_encoder_norm_affine,
    standardize_kernels,
)
from src.vit import ViT_Tiny


def test_directional_cls_mask_isolates_spatial_patches():
    model = ViT_Tiny(
        num_classes=10,
        out_dims=32,
        patch_size=4,
        use_cls_token=True,
        cls_head=True,
        cls_mask_patch_queries=True,
        roi_head=True,
        dtype="float32",
    )
    rng = jax.random.PRNGKey(42)
    x = jax.random.normal(jax.random.PRNGKey(1), (2, 16, 16, 3))
    variables = model.init({"params": rng, "dropout": rng}, x, train=False)

    tok1, _ = model.apply(variables, x, train=False, method="encode_tokens")

    # Mutate cls_token wildly -> spatial patch tokens [:, 1:, :] must be bit-identical.
    p_mut = {**variables["params"], "cls_token": variables["params"]["cls_token"] + 50.0}
    tok2, _ = model.apply({"params": p_mut, "batch_stats": variables["batch_stats"]}, x, train=False, method="encode_tokens")
    np.testing.assert_array_equal(np.asarray(tok1[:, 1:, :]), np.asarray(tok2[:, 1:, :]))
    assert not np.allclose(np.asarray(tok1[:, 0, :]), np.asarray(tok2[:, 0, :]))


def test_standardize_kernels_and_pin_encoder_norm_preserve_cls_norm():
    model = ViT_Tiny(
        num_classes=10,
        out_dims=32,
        patch_size=4,
        use_cls_token=True,
        cls_head=True,
        cls_mask_patch_queries=True,
        roi_head=True,
        dtype="float32",
    )
    rng = jax.random.PRNGKey(7)
    variables = model.init({"params": rng, "dropout": rng}, jnp.ones((1, 16, 16, 3)), train=True)
    params = variables["params"]

    # Perturb encoder_norm and cls_norm affines with distinct non-uniform directions
    dim = int(params["Transformer"]["encoder_norm"]["scale"].size)
    dir_enc = jnp.linspace(1.0, 5.0, dim, dtype=jnp.float32)
    dir_cls = jnp.linspace(5.0, 1.0, dim, dtype=jnp.float32)
    tr = dict(params["Transformer"])
    tr["encoder_norm"] = {
        "scale": dir_enc,
        "bias": jnp.full_like(tr["encoder_norm"]["bias"], -0.7),
    }
    tr["cls_norm"] = {
        "scale": dir_cls,
        "bias": jnp.full_like(tr["cls_norm"]["bias"], 0.4),
    }
    params_mod = {**params, "Transformer": tr}

    pinned = pin_encoder_norm_affine(params_mod)
    enc_s = np.asarray(pinned["Transformer"]["encoder_norm"]["scale"])
    cls_s = np.asarray(pinned["Transformer"]["cls_norm"]["scale"])
    # Both norms are pinned onto the sphere ||gamma||_2 == sqrt(D), bias == 0, while keeping distinct directions
    np.testing.assert_allclose(np.linalg.norm(enc_s), np.sqrt(dim), atol=1e-4)
    np.testing.assert_allclose(np.linalg.norm(cls_s), np.sqrt(dim), atol=1e-4)
    np.testing.assert_allclose(np.asarray(pinned["Transformer"]["encoder_norm"]["bias"]), 0.0)
    np.testing.assert_allclose(np.asarray(pinned["Transformer"]["cls_norm"]["bias"]), 0.0)
    cos_enc = float(np.dot(enc_s, np.asarray(dir_enc)) / (np.linalg.norm(enc_s) * np.linalg.norm(dir_enc)))
    cos_cls = float(np.dot(cls_s, np.asarray(dir_cls)) / (np.linalg.norm(cls_s) * np.linalg.norm(dir_cls)))
    assert cos_enc > 0.99999 and cos_cls > 0.99999

    ws = standardize_kernels(pinned, ws_self_attention=True)
    q_k = np.asarray(ws["Transformer"]["encoderblock_0"]["SelfAttention_0"]["query"]["kernel"])
    # Universal fan-in Weight Standardization: zero mean and L2 norm sqrt(2) per output channel
    np.testing.assert_allclose(q_k.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(np.square(q_k), axis=0), 2.0, atol=1e-3)
    # head_linear must NOT be weight-standardized
    np.testing.assert_array_equal(
        np.asarray(ws["head_linear"]["kernel"]),
        np.asarray(pinned["head_linear"]["kernel"]),
    )


def test_decoupled_clipping_and_leaf_rms_cap():
    grads = {
        "Transformer": {"w": jnp.full((4, 4), 10.0)},  # norm = 40
        "head_linear": {"kernel": jnp.full((4, 4), 1.0)},  # norm = 4
        "centroids": jnp.full((4, 4), 0.0),
    }
    tx = clip_ssl_and_probe_by_global_norm(probe_max_norm=2.0, ssl_max_norm=0.5)
    st = tx.init(grads)
    clipped, _ = tx.update(grads, st)
    np.testing.assert_allclose(float(jnp.linalg.norm(clipped["Transformer"]["w"])), 0.5, atol=1e-5)
    np.testing.assert_allclose(float(jnp.linalg.norm(clipped["head_linear"]["kernel"])), 2.0, atol=1e-5)

    # Per-leaf RMS cap caps extreme Adam steps cleanly
    tx_adam = adam_with_update_rms_clip(learning_rate=1.0, max_update_rms=0.25)
    p = {"a": jnp.zeros((16,), dtype=jnp.float32)}
    o_st = tx_adam.init(p)
    upd, _ = tx_adam.update({"a": jnp.ones((16,), dtype=jnp.float32) * 5.0}, o_st, p)
    rms = float(jnp.sqrt(jnp.mean(jnp.square(upd["a"]))))
    assert rms <= 0.25 + 1e-5


def test_update_step_multicrop_dcls_roi_and_spike_guard():
    cfg = Config(
        dataset="uoft-cs/cifar10",
        num_classes=10,
        img_size=16,
        base_size=16,
        arch="vit_tiny",
        vit_patch_size=4,
        emb_dims=32,
        mlp_head_hidden_dim=64,
        batch_size=4,
        multi_crop=True,
        n_global_crops=2,
        n_local_crops=2,
        local_crop_size=8,
        compute_dtype="float32",
        loss_chunk_size=0,
        encoder_seq_chunk=0,
        vit_drop_path=0.10,
        cls_loss_weight=0.05,
        roi_align_weight=0.02,
    )
    model = ViT_Tiny(
        num_classes=10,
        out_dims=32,
        mlp_head_hidden_dim=64,
        patch_size=4,
        use_cls_token=True,
        cls_head=True,
        cls_mask_patch_queries=True,
        roi_head=True,
        pooling="certainty",
        pos_embed_base_grid=4,
        drop_path_rate=0.10,
        dtype="float32",
    )
    rng = jax.random.PRNGKey(0)
    variables = model.init({"params": rng, "dropout": rng}, jnp.ones((1, 16, 16, 3)), train=True)
    params = standardize_kernels(variables["params"], ws_self_attention=True)
    bs = variables["batch_stats"]
    opt = optax.chain(
        clip_ssl_and_probe_by_global_norm(probe_max_norm=10.0, ssl_max_norm=0.35),
        adam_with_update_rms_clip(learning_rate=1e-3, max_update_rms=0.50),
    )
    opt_state = opt.init(params)
    loss_scale = LossScale(is_on=False)
    loss_opts = loss_options_from_config(cfg)

    n_dev = jax.local_device_count()
    per_dev = max(2, 4 // n_dev)
    imgs_g = jax.random.normal(jax.random.PRNGKey(1), (n_dev, per_dev, 2, 16, 16, 3))
    imgs_l = jax.random.normal(jax.random.PRNGKey(2), (n_dev, per_dev, 2, 8, 8, 3))
    labels = jnp.zeros((n_dev, per_dev, 4), dtype=jnp.int32)
    areas = jnp.full((n_dev, per_dev, 4), 0.5, dtype=jnp.float32)
    boxes = jnp.broadcast_to(
        jnp.array([0.1, 0.1, 0.9, 0.9, 0.0], dtype=jnp.float32),
        (n_dev, per_dev, 4, 5),
    )

    out = update_step(
        model.apply,
        replicate(params),
        replicate(bs),
        replicate(params),
        replicate(bs),
        opt,
        replicate(opt_state),
        replicate(loss_scale),
        (imgs_g, imgs_l),
        labels,
        jax.random.split(jax.random.PRNGKey(3), n_dev),
        np.full(n_dev, 0.99, dtype=np.float32),
        True,
        loss_opts,
        replicate(jnp.array(-1.0, jnp.float32)),
        True,
        areas,
        boxes,
        np.full(n_dev, 0.5, dtype=np.float32),
        np.full(n_dev, 0.5, dtype=np.float32),
    )
    new_params, _new_bs, _ema_p, _ema_bs, _opt, _ls, loss_val, cent_acc, metrics, loss_ref = out
    assert np.isfinite(float(loss_val[0]))
    assert np.isfinite(float(cent_acc[0]))
    assert float(loss_ref[0]) > 0.0
    assert "cls_loss_total" in metrics and "roi_loss" in metrics
    # encoder_norm stayed pinned on the sphere ||gamma|| = sqrt(D), bias = 0 after update
    enc_s_after = np.asarray(new_params["Transformer"]["encoder_norm"]["scale"][0])
    np.testing.assert_allclose(np.linalg.norm(enc_s_after), np.sqrt(enc_s_after.size), atol=1e-4)
    np.testing.assert_allclose(np.asarray(new_params["Transformer"]["encoder_norm"]["bias"][0]), 0.0)
    assert not spike_breaker_tripped(5, 250)
    assert spike_breaker_tripped(251, 250)
