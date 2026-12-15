# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Configuration dataclasses for Sinter-SSL pretraining and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from flax import struct
import simple_parsing


@struct.dataclass
class AugmentationConfig:
    """Pure-JAX GPU augmentation and multi-crop geometry configuration."""

    crop_to_bbox: float = 0.0
    brightness: Tuple[float, float] = (0.0, 0.4)
    contrast: Tuple[float, float] = (0.6, 1.4)
    saturation: Tuple[float, float] = (0.8, 1.2)
    hue: Tuple[float, float] = (0.0, 0.1)
    grayscale: float = 0.2
    flip: float = 0.5
    affine: float = 0.0
    rotation: Tuple[float, float] = (0.0, 0.0)
    translation: Tuple[float, float] = (0.0, 0.0)
    shearing: Tuple[float, float] = (0.0, 0.0)
    scale: Tuple[float, float] = (1.0, 1.0)
    crop_area: Tuple[float, float] = (0.08, 1.0)
    crop_aspect_ratio: Tuple[float, float] = (0.75, 1.333333333)
    crop: float = 1.0
    blur: float = 0.5
    rot90: float = 0.0
    # Multi-crop per-group crop-area ranges (global crops at img_size, local crops at local_crop_size).
    global_crop_area: Tuple[float, float] = (0.32, 1.0)
    local_crop_area: Tuple[float, float] = (0.05, 0.32)
    log_uniform_aspect: bool = True
    crop_first: bool = True
    color_jitter_prob: float = 0.8
    blur_sigma: Tuple[float, float] = (0.1, 2.0)
    blur_kernel_frac: float = 0.1
    solarize: float = 0.0
    global_blur_probs: Tuple[float, float] = (1.0, 0.1)
    global_solarize_probs: Tuple[float, float] = (0.0, 0.2)


@dataclass
class Config(simple_parsing.helpers.Serializable):
    """Master configuration schema for Sinter-SSL pretraining and evaluation."""

    # --- Dataset ---
    dataset: str | None = None
    num_classes: int | None = None
    img_size: int | None = None
    base_size: int | None = None
    # When > 0 on train split, pad aspect-preserving shortest-edge=base_size images
    # onto a [canvas, canvas, 3] uint8 canvas with per-image valid_hw bounds so GPU
    # RandomResizedCrop samples across the full unpadded image with zero OOB.
    preserve_aspect_canvas: int = 0
    # Whether datasets with ground-truth bounding boxes (e.g. CUB-200-2011) crop to
    # bbox during decode/cache. False builds an isolated `_nobbox_` full-scene cache.
    use_bbox_crop: bool = True
    rebuild_cache: bool = False
    labels: Tuple[str, ...] | None = None

    # --- Model (Vision Transformer) ---
    arch: str = "vit_small"  # "vit_tiny" | "vit_small" | "vit_base" | "vit_large"
    vit_patch_size: int = 16
    emb_dims: int = 512
    mlp_head_hidden_dim: int = 2048
    model_weights: str | None = None
    # Spatial pooling before the SSL head & offline readouts:
    # "certainty" (parameter-free z/(1+z)) | "mean" | "dual" | "cls" | "cls_certainty" | "cls_dual".
    pooling: str = "certainty"
    # Scale-normalized 2D sin-cos grid coordinates [0, base_grid - 1] so multi-crop
    # local grids (e.g. 6x6) span the same spatial frame as global grids (14x14).
    pos_embed_interpolate: bool = True
    # Softmax implementation inside ViT attention: "barron" (arXiv:2610.31642) | "standard".
    attn_softmax_mode: str = "barron"
    # Number of final Transformer blocks concatenated during offline evaluation.
    n_last_blocks: int = 1

    # --- Training & Multi-Crop ---
    epochs: int = 200
    batch_size: int = 1024
    image_variants: int = 2
    multi_crop: bool = True
    n_global_crops: int = 4
    n_local_crops: int = 20
    local_crop_size: int = 96
    compute_dtype: str = "bfloat16"
    seed: int = 42

    # --- Zero-Weight-Decay Spherical Gauge Pinning ---
    kernel_standardization: bool = True
    ws_self_attention: bool = True
    pin_encoder_norm_affine: bool = True

    # --- Spatial Grain Sintering Loss ---
    # Bounded-asymptote log-energy radial gate:
    # "maxent_half" (c_max * sigmoid((log z - log z0) / s)) | "legacy" (z/(1+z)) | "maxent" | "none".
    mag_gate_mode: str = "maxent_half"
    mag_gate_z0: float = 0.05
    mag_gate_width: float = 0.25
    mag_gate_cmax: float = 0.5
    # Positive-distance auto-scaling when pos_scale < 0: "inv_m" (c_bar / M) | "legacy" | "inv_m_view" | "m2_matched".
    pos_scale_mode: str = "inv_m"
    pos_scale: float = -1.0
    crop_area_weighting: bool = True
    center_loss_weight: float = 1.0

    # --- Directional [CLS] Leave-One-Out Branch ---
    use_cls_token: bool = True
    # One-way directional mask (patches -> [CLS] only; spatial patch queries never attend to [CLS]).
    cls_mask_patch_queries: bool = True
    cls_loss_weight: float = 0.05
    cls_sharp_temp: float = 0.25
    cls_use_local_temp: bool = True
    cls_repel_shield: bool = True
    cls_repel_gamma: float = 2.0
    cls_repel_quantile_cap: float = 0.10
    cls_area_weight_pos: bool = True
    cls_center_loss_weight: float = 1.0
    cls_loo_pos: bool = True

    # --- LayerNorm-Detached Zero-Radial-Force Tangent RoI Correspondence ---
    roi_align_weight: float = 0.02

    # --- Collapse-Free Barron (arXiv:2610.31642) Loss Modes ---
    probe_ce_mode: str = "barron"  # "barron" | "standard"
    ssl_bce_mode: str = "barron"  # "barron" | "legacy"
    # Stratified label fraction in (0, 1] for the detached online monitoring probe.
    label_fraction: float = 1.0

    augs: AugmentationConfig = field(default_factory=AugmentationConfig)

    # --- Optimization & Stability Guards ---
    lr: float = 3e-3
    min_lr_ratio: float = 0.01
    warmup_epochs: int = 10
    weight_decay: float = 0.0
    # Detached online-probe global-norm clip (or joint clip when ssl_grad_clip_norm == 0).
    grad_clip_norm: float = 10.0
    # Dedicated SSL trunk + projection head global-norm clip (decoupled from detached online probe).
    ssl_grad_clip_norm: float = 0.12
    # Adafactor-style per-leaf RMS cap on the unscaled Adam update step.
    adam_max_update_rms: float = 0.50
    # Stochastic depth (linear 0 -> vit_drop_path across blocks) with post-warmup ramp.
    vit_drop_path: float = 0.08
    vit_drop_path_warmup_ramp: bool = True
    vit_drop_path_ramp_epochs: int = 20
    # Spike guard (skips steps with loss > factor * running EMA ref) & consecutive-skip circuit breaker.
    spike_guard_factor: float = 3.0
    spike_guard_max_consecutive_skips: int = 250
    # Passive evaluation-only EMA shadow (never enters the training objective).
    ema_decay: float = 0.9992
    ema_decay_end: float = 0.9996

    # --- Constant-Memory Single-GPU Execution ---
    loss_chunk_size: int = 256
    encoder_seq_chunk: int = 1024
    aug_chunk_size: int = 256
    alloc_warmup_step: bool = False

    # --- Checkpointing, Resume & Evaluation ---
    resume_from: str = ""
    resume_epoch: int = 0
    checkpoint_dir: str = "./checkpoints"
    checkpoint_every_epochs: int = 25
    checkpoint_milestones: str = "50,75,100,125,150,165,180,190,200"
    save_final_checkpoint: bool = True
    save_latest_checkpoint: bool = True
    eval_against: str = "both"  # "train" | "test" | "both"
    eval_ks: Tuple[int, ...] = (1, 2, 3, 5, 10, 30, 100, 200, 300)
    knn_chunk_size: int = 1000
    knn_standardize: bool = False
    knn_whitening: str = "none"  # "none" | "zscore" | "zca"
    knn_zca_reg: float = 0.05
    knn_zca_power: float = 1.0
    knn_metric: str = "euclidean"  # "euclidean" | "cosine"
    knn_weighting: str = "uniform"  # "uniform" | "temperature" | "student_t" | "distance"
    knn_temperature: float = 0.07
    eval_ncm: bool = False
    eval_batch_size: int = 512
    output_dir: str = "./output"
    save_embeddings: bool = False
    run_final_eval: bool = False
    use_trackio: bool = True
    trackio_project: str = "sinter-ssl"
    trackio_dir: str | None = None
    trackio_log_traces: bool = True
    trackio_capture_console: bool = False
    trackio_pca_every_epochs: int = 0
    run_name: str | None = None
    run_group: str | None = None
    max_steps_per_epoch: int = 0

    def __str__(self) -> str:
        import json

        config_str = json.dumps(self.to_dict(), indent=4)
        return f"\n{'=' * 60}\nConfig:\n{'=' * 60}\n{config_str}\n{'=' * 60}\n"
