# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Tests for multi-crop augmentation boxes/areas, configs, checkpointing, and float64 manifold soup."""

from __future__ import annotations

import os
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from configs import (
    get_cifar10_config,
    get_cifar100_config,
    get_cub200_config,
    get_in1k_config,
)
from src.augmentations import batched_augment_multicrop
from src.base_config import AugmentationConfig
from src.checkpointing import (
    build_model_from_config,
    load_checkpoint,
    load_checkpoint_metadata,
    resolve_weights_path,
    save_checkpoint,
    save_safetensors,
    soup_checkpoints,
)
from src.step import loss_options_from_config


def test_all_paper_config_presets_validate():
    for getter in (
        get_in1k_config,
        get_cifar10_config,
        get_cifar100_config,
        get_cub200_config,
    ):
        cfg = getter()
        opts = loss_options_from_config(cfg)
        assert opts.mag_gate_mode == "maxent_half"
        assert opts.pos_scale_mode == "inv_m"
        assert opts.use_cls_token is True
        assert opts.cls_loo_pos is True
        assert opts.roi_align_weight == 0.02
        assert cfg.weight_decay == 0.0
        assert cfg.kernel_standardization is True
        assert cfg.ws_self_attention is True
        assert cfg.pin_encoder_norm_affine is True


def test_multicrop_augment_returns_valid_areas_and_boxes_on_canvas():
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(4, 48, 48, 3), dtype=np.uint8)
    valid_hw = np.array([[48, 36], [32, 48], [40, 40], [48, 48]], dtype=np.int32)
    augs = AugmentationConfig(
        crop=1.0,
        global_crop_area=(0.4, 1.0),
        local_crop_area=(0.1, 0.35),
        blur=0.0,
    )
    (g, loc), areas, boxes = batched_augment_multicrop(
        jnp.asarray(imgs),
        jax.random.PRNGKey(42),
        augs,
        n_global=2,
        n_local=3,
        img_size=24,
        local_size=12,
        valid_hw=jnp.asarray(valid_hw),
        return_crop_areas=True,
        return_crop_boxes=True,
    )
    assert g.shape == (4, 2, 24, 24, 3)
    assert loc.shape == (4, 3, 12, 12, 3)
    assert areas.shape == (4, 5)
    assert boxes.shape == (4, 5, 5)
    areas_np = np.asarray(areas)
    boxes_np = np.asarray(boxes)
    assert np.all(areas_np > 0.0) and np.all(areas_np <= 1.0 + 1e-5)
    # crop_boxes format is (y0, x0, h, w, flip) normalized to [0, 1]
    assert np.all(boxes_np[..., 0] >= -1e-5) and np.all(boxes_np[..., 1] >= -1e-5)
    assert np.all(boxes_np[..., 2] > 0.0) and np.all(boxes_np[..., 3] > 0.0)
    assert np.all(boxes_np[..., 0] + boxes_np[..., 2] <= 1.0 + 1e-4)
    assert np.all(boxes_np[..., 1] + boxes_np[..., 3] <= 1.0 + 1e-4)


def test_checkpoint_roundtrip_and_manifold_soup(tmp_path):
    cfg = get_cifar10_config()
    cfg.arch = "vit_tiny"
    cfg.emb_dims = 32
    cfg.mlp_head_hidden_dim = 64
    cfg.img_size = 16
    cfg.compute_dtype = "float32"
    model = build_model_from_config(cfg)

    p1_vars = model.init(
        {"params": jax.random.PRNGKey(1), "dropout": jax.random.PRNGKey(2)},
        jnp.ones((1, 16, 16, 3)),
        train=True,
    )
    p2_vars = model.init(
        {"params": jax.random.PRNGKey(3), "dropout": jax.random.PRNGKey(4)},
        jnp.ones((1, 16, 16, 3)),
        train=True,
    )

    c1 = os.path.join(tmp_path, "ep180.pkl")
    c2 = os.path.join(tmp_path, "ep200.pkl")
    out = os.path.join(tmp_path, "soup.pkl")

    save_checkpoint(c1, p1_vars["params"], p1_vars["batch_stats"], config=cfg, extra_meta={"epoch": 180})
    save_checkpoint(c2, p2_vars["params"], p2_vars["batch_stats"], config=cfg, extra_meta={"epoch": 200})

    loaded, meta = load_checkpoint(c1, weights_only=True)
    assert meta["epoch"] == 180
    assert "params" in loaded and "batch_stats" in loaded

    soup_vars, soup_meta = soup_checkpoints([c1, c2], out, project_manifold=True)
    assert os.path.exists(out) and os.path.exists(out + ".meta.json")
    assert soup_meta["soup_epochs"] == [180, 200]

    # Verify manifold projection restored He fan-in norm (||w|| = sqrt(2), var = 2/fan_in) and pinned encoder_norm
    q_k = np.asarray(
        soup_vars["params"]["Transformer"]["encoderblock_0"]["SelfAttention_0"]["query"]["kernel"]
    )
    np.testing.assert_allclose(q_k.mean(axis=0), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.sum(np.square(q_k), axis=0), 2.0, atol=1e-3)
    np.testing.assert_allclose(
        np.asarray(soup_vars["params"]["Transformer"]["encoder_norm"]["scale"]), 1.0
    )


def test_safetensors_roundtrip_sanitization_soup_and_exact_forward(tmp_path):
    cfg = get_cifar10_config()
    cfg.arch = "vit_tiny"
    cfg.dataset = "ILSVRC/imagenet-1k"
    cfg.emb_dims = 32
    cfg.mlp_head_hidden_dim = 64
    cfg.img_size = 16
    cfg.compute_dtype = "float32"
    model = build_model_from_config(cfg)

    p1_vars = model.init(
        {"params": jax.random.PRNGKey(11), "dropout": jax.random.PRNGKey(12)},
        jnp.ones((1, 16, 16, 3)),
        train=True,
    )
    p2_vars = model.init(
        {"params": jax.random.PRNGKey(13), "dropout": jax.random.PRNGKey(14)},
        jnp.ones((1, 16, 16, 3)),
        train=True,
    )

    pkl_path = os.path.join(tmp_path, "ep180.pkl")
    st1_path = os.path.join(tmp_path, "ep180.safetensors")
    st2_path = os.path.join(tmp_path, "ep200.safetensors")
    soup_st = os.path.join(tmp_path, "soup.safetensors")

    dirty_extra = {
        "epoch": 180,
        "is_ema": True,
        "checkpoint_dir": "/home/private_user/checkpoints/run1",
        "soup_sources": ["./checkpoints/secret_run/ep180.pkl"],
        "custom_path": "/Users/private/weights.pkl",
        "stray_local": "/home/private_user/data",
    }
    save_checkpoint(
        pkl_path, p1_vars["params"], p1_vars["batch_stats"], config=cfg, extra_meta=dirty_extra
    )
    save_checkpoint(
        st1_path, p1_vars["params"], p1_vars["batch_stats"], config=cfg, extra_meta=dirty_extra
    )
    save_checkpoint(
        st2_path, p2_vars["params"], p2_vars["batch_stats"], config=cfg, extra_meta={"epoch": 200}
    )

    # Safetensors is self-contained (no sidecar required) and strips all private/local paths.
    assert not os.path.exists(st1_path + ".meta.json")
    meta = load_checkpoint_metadata(st1_path)
    assert meta is not None
    assert meta["epoch"] == 180
    assert meta["arch"] == "vit_tiny"
    assert meta["dataset"] == "ILSVRC/imagenet-1k"
    assert meta["has_opt_state"] is False
    for forbidden in ("checkpoint_dir", "soup_sources", "custom_path", "stray_local"):
        assert forbidden not in meta

    # Bit-exact forward parity between .pkl and .safetensors
    pkl_vars, _ = load_checkpoint(pkl_path, weights_only=True)
    st_vars, st_meta = load_checkpoint(st1_path, weights_only=True)
    assert st_meta["epoch"] == 180

    x = jax.random.normal(jax.random.PRNGKey(99), (2, 16, 16, 3), dtype=jnp.float32)
    out_pkl = model.apply(pkl_vars, x, train=False)
    out_st = model.apply(st_vars, x, train=False)
    for a, b in zip(jax.tree_util.tree_leaves(out_pkl), jax.tree_util.tree_leaves(out_st)):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # bfloat16 leaf round-trip preserves exact dtype and bits
    bf16_path = os.path.join(tmp_path, "bf16.safetensors")
    bf16_params = {"w": jnp.asarray([1.5, -0.25, 3.0], dtype=jnp.bfloat16)}
    save_safetensors(bf16_path, bf16_params, {}, extra_meta={"arch": "vit_small"})
    bf16_loaded, _ = load_checkpoint(bf16_path, weights_only=True)
    assert bf16_loaded["params"]["w"].dtype == np.asarray(bf16_params["w"]).dtype
    np.testing.assert_array_equal(bf16_loaded["params"]["w"], np.asarray(bf16_params["w"]))

    # Safetensors rejects optimizer/train resume state
    with pytest.raises(ValueError, match="weights and metadata only"):
        save_checkpoint(st1_path, p1_vars["params"], p1_vars["batch_stats"], opt_state={"x": 1})

    # Manifold soup directly from .safetensors -> .safetensors strips soup_sources paths
    soup_vars, _ = soup_checkpoints([st1_path, st2_path], soup_st, project_manifold=True)
    soup_reloaded, soup_meta = load_checkpoint(soup_st, weights_only=True)
    assert soup_meta["is_soup"] is True
    assert soup_meta["soup_epochs"] == [180, 200]
    assert "soup_sources" not in soup_meta
    for a, b in zip(
        jax.tree_util.tree_leaves(soup_vars["params"]),
        jax.tree_util.tree_leaves(soup_reloaded["params"]),
    ):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def test_resolve_weights_path_hf_uri():
    assert resolve_weights_path("local/model.safetensors") == "local/model.safetensors"
    with pytest.raises(ValueError, match="Invalid hf://"):
        resolve_weights_path("hf://only_owner/only_repo")

    with patch("huggingface_hub.hf_hub_download", return_value="/cache/w.safetensors") as mock_dl:
        got = resolve_weights_path("hf://4rtemi5/sinter-ssl@v1/sub/model.safetensors")
        assert got == "/cache/w.safetensors"
        mock_dl.assert_called_once_with(
            repo_id="4rtemi5/sinter-ssl",
            filename="sub/model.safetensors",
            revision="v1",
        )
