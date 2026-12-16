# Sinter-SSL: Teacher-Free Self-Supervised Visual Representation Learning via Euclidean Grain Compression

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://pisoni.ai/Sinter-SSL.pdf)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25292695.svg)](https://doi.org/10.5281/zenodo.25292695)
[![Blog Post](https://img.shields.io/badge/Blog-pisoni.ai%2Fposts%2Fsinter--ssl-2563eb.svg)](https://pisoni.ai/posts/sinter-ssl/)
[![Hugging Face Weights](https://img.shields.io/badge/Weights-Hugging%20Face-ffd21e.svg)](https://huggingface.co/4rtemi5/sinter-ssl)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13+-3776ab.svg)](https://www.python.org/)
[![JAX / Flax](https://img.shields.io/badge/JAX%20%7C%20Flax-CUDA%2013-0f766e.svg)](https://github.com/jax-ml/jax)
[![License](https://img.shields.io/badge/License-AGPL--3.0--or--later%20%2F%20Commercial-4b5563.svg)](LICENSE)

Official JAX/Flax implementation of **Sinter-SSL**, by **Raphael Pisoni**.

- **Paper:** [pisoni.ai/Sinter-SSL.pdf](https://pisoni.ai/Sinter-SSL.pdf) ([DOI: 10.5281/zenodo.25292695](https://doi.org/10.5281/zenodo.25292695))
- **Companion Blog Post:** [pisoni.ai/posts/sinter-ssl](https://pisoni.ai/posts/sinter-ssl/)
- **Pretrained Weights (ImageNet-1k ViT-S/16):** [huggingface.co/4rtemi5/sinter-ssl](https://huggingface.co/4rtemi5/sinter-ssl)

<p align="center">
  <img alt="Linear 3D centroid-subspace projection of Sinter-SSL CIFAR-10 test embeddings" src="assets/cifar10_3d_embeddings_dark.gif" width="720">
  <br>
  <sub><em>Pure linear 3D projection (no t-SNE/UMAP) of all 10,000 CIFAR-10 test-set embeddings from a frozen 200-epoch self-supervised Sinter-SSL ViT-S/4 backbone into the Power-ZCA class-centroid subspace (zero labels used during pretraining; colored by class only for visualization).</em></sub>
</p>

---

## Overview

**Sinter-SSL** trains a single Vision Transformer from scratch directly in **unnormalized Euclidean space** ($`\mathbb{R}^d`$) with **strictly zero weight decay** ($`\lambda_{\text{wd}} = 0`$), **no momentum EMA teacher in the training objective**, **no prototype banks or Sinkhorn optimal transport**, and **no forced Gaussian covariance whitening**.

Preserving vector magnitude relative to the coordinate origin $`\mathbf{0}`$ turns every token vector $`\mathbf{h}_t \in \mathbb{R}^{D_{\text{enc}}}`$ into two orthogonal information carriers: its direction (*what* is present) and its radial energy $`z_t = \frac{1}{D_{\text{enc}}}\lVert\mathbf{h}_t\rVert_2^2`$ (*how much* view-consistent foreground evidence is present). Because uninformative background clutter contracts toward $`\mathbf{0}`$ while coherent objects coalesce around live uncertainty-shrunk instance barycenters $`\boldsymbol{\mu}_n \in \mathbb{R}^d`$, the parameter-free spatial radial gate $`z_t / (1 + z_t)`$ emerges automatically as an $`O(T)`$ zero-shot foreground detector without register tokens, eigensolvers, or Gram-anchoring teachers.

### Core Mechanisms

1. **Zero-Weight-Decay Spherical Gauge Pinning:** Universal fan-in weight standardization across patch-embedding, MLP, and self-attention projections (`Q, K, V, out`) paired with unit-sphere affine pinning ($`\lVert\boldsymbol{\gamma}_{\text{spatial}}\rVert_2 = \sqrt{D_{\text{enc}}}`$, $`\boldsymbol{\beta}_{\text{spatial}} = \mathbf{0}`$) eliminates affine LayerNorm–BatchNorm drift at $`\lambda_{\text{wd}} = 0`$.
2. **Spatial Grain Sintering** ($`\mathcal{L}_{\text{spatial}}`$): Area-weighted multi-crop views ($`4 \times 224^2 + 20 \times 96^2`$ on ImageNet-1k) are gated by a bounded-asymptote log-energy radial gate ($`c_{\max} = 0.5,\; z_0 = 0.05,\; s = 0.25`$) and multi-view SNR agreement $`\rho_{n,m}`$, coalescing around live shrunk barycenters $`\boldsymbol{\mu}_n = \sum_m \alpha_{n,m} c_{n,m} \mathbf{x}_{n,m}`$ under a temperature-free heavy-tailed Student-$`t`$ kernel ($`\nu = 0.9`$, $`F_{\text{neg}} \propto D^{-1.9}`$) and adaptive logarithmic origin barrier.
3. **Directional `[CLS]` Leave-One-Out Sintering** ($`0.05\,\mathcal{L}_{\text{CLS}}`$): One-way attention ($`\text{patches} \to \text{[CLS]}`$ only; spatial patches never attend to `[CLS]`) with an isolated free $`\mathrm{LN}_{\text{cls}}`$, leave-one-out global targets, and a quantile-capped variance repulsion shield ($`V_{\text{glob}}`$).
4. **LayerNorm-Detached Zero-Radial-Force Tangent RoI Correspondence** ($`0.02\,s_{\text{roi}}(t)\,\mathcal{L}_{\text{RoI}}`$): Aligns overlapping local ($`96^2`$) foreground tokens to bilinearly sampled global ($`224^2`$) targets via a 1-homogeneous norm-preserving residual predictor whose gradients lie strictly in the orthogonal tangent plane ($`\partial \mathcal{L}_{\text{RoI}} / \partial \lVert\mathbf{h}_\ell\rVert_2 = 0`$) with $`\mathrm{LN}_{\text{spatial}}`$ parameters detached.
5. **Collapse-Free Low-Precision Numerics & Single-GPU Constant-Memory Execution:** Max-excluded `log1p` softmax and cross-entropy ([Barron et al., 2026](https://arxiv.org/abs/2610.31642)) eliminate `bfloat16` rounding collapse across attention, SSL BCE, and probes; tiled $`K`$-chunked `lax.scan` reductions and resolution-grouped micro-batching fit $`N = 1024 \times 24\text{ crops} = 24{,}576`$ views/step inside **one 32 GB GPU** (25.3 GiB VRAM, 0 / 250,200 skipped steps).

---

## Headline Paper Results (All Trained on 1× RTX 5090, 200 Epochs, $`\lambda_{\text{wd}} = 0`$)

### ImageNet-1k (ViT-S/16, 24 Crops)

| Backbone Readout | Dim | Online Centroid | Raw Euc. 20-NN | Power-ZCA 20-NN | Low-Shot 1% / 10% L2 | Frozen Probe (Val-Sel) | Online-Aug Probe (Top-1 / Top-5) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Final-Block Spatial ($`L=1`$) | 384 | 65.86% | 52.93% | 60.90% | 46.61% / 60.74% | 67.63% | — |
| Final-Block `[CLS]` + Spatial ($`L=1`$) | 768 | 65.86% | **55.50%** | 62.01% | **47.19%** / **61.35%** | 68.72% | — |
| 4-Block `[CLS]` + Spatial ($`L=4`$, Val-Sel) | 3072 | 65.86% | 51.42% | **64.25%** | 44.87% / 60.58% | **70.13%** | — |
| 4-Block `[CLS]` + Spatial + Mean ($`L=4`$) | 4608 | 65.86% | 49.06% | 63.87% | 44.14% / 60.19% | **70.18%** | **71.16%** / **90.05%** |
| Manifold Soup $`\{180,190,200\}`$ ($`L=4`$ / Best) | 4608 | 65.72% | **55.56%** ($`L=1`$) | 64.17% (3072-D) | 47.10% / 61.35% ($`L=1`$) | 70.16% *(70.09% 3072-D)* | — |

### Zero-Shot Foreground Localization on CUB-200-2011 ($`N = 5{,}794`$ Uncropped Test Images)

| Frozen 200-Ep ImageNet-1k Sinter-SSL Tap | Complexity | Box-Int. AUROC | Mask mIoU | Box mIoU | CorLoc@0.5 (Train-Sel $`\tau`$) | CorLoc@0.5 (Fixed $`\tau=0.50`$ / Otsu) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Spatial Radial Gate** $`z_t/(1+z_t)`$ **(EMA)** | $`O(T)`$ (0-param) | **93.41%** | **58.31%** | 62.26% | **85.33%** | **82.26%** / **77.63%** |
| **Spatial Radial Gate** $`z_t/(1+z_t)`$ **(Live** $`\theta_{\text{live}}`$**)** | $`O(T)`$ (0-param) | 93.39% | 58.27% | 62.26% | **85.09%** | **82.38%** / **77.32%** |
| Spatial Radial Gate $`z_t/(1+z_t)`$ (Soup $`\{180,190,200\}`$) | $`O(T)`$ (0-param) | 93.39% | 58.27% | 62.21% | 85.02% | — |
| Directional `[CLS]` Patch Attention | $`O(T)`$ (0-param) | 91.70% | 40.81% | 59.00% | 73.32% | — |
| Radial-Weighted Soft TokenCut | $`O(T^3)`$ eig. | 89.44% | 51.65% | **69.36%** | 82.53% | 72.02% / 60.41% |

### CIFAR-10, CIFAR-100 & CUB-200-2011 (200 Epochs From Scratch & Frozen Transfer)

| Benchmark & Setting | Backbone | Views | Online-Aug Probe (Frozen Val-Sel) | Power-ZCA 20-NN | Low-Shot 10% / 1% (or 1-Shot) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **CIFAR-10** (From Scratch) | ViT-T/4 (5.4M) | 12 (4+8) | **94.44%** (93.91%) | 94.87% | 93.76% / 91.39% |
| **CIFAR-10** (From Scratch) | ViT-S/4 (21.3M) | 14 (4+10) | 94.24% (93.68%) | **95.28%** | **94.51%** / **92.22%** |
| **CIFAR-100** (From Scratch) | ViT-T/4 (5.4M) | 12 (4+8) | **75.44%** (73.65%) | 74.05% | 65.72% / 51.89% |
| **CIFAR-100** (From Scratch) | ViT-S/4 (21.3M) | 14 (4+10) | 75.31% (74.23% / **75.54%** Soup dual) | **74.58%** (74.77% Soup) | **68.40%** / **56.21%** |
| **CUB-200-2011** (Scratch, Cropped) | ViT-S/16 | 16 (4+12) | **48.39%** (45.94%) | 35.78% | 21.82% / 11.62% |
| **CUB-200-2011** (Scratch, Uncropped) | ViT-S/16 | 16 (4+12) | **34.43%** (33.71%) | 20.26% | 11.96% / 6.37% |
| **CUB-200-2011** (Frozen IN-1k Transfer, Cropped) | ViT-S/16 | — | **63.03%** (61.22%) | **51.81%** | 23.68% / 10.46% |
| **CUB-200-2011** (Frozen IN-1k Transfer, Uncropped) | ViT-S/16 | — | 57.82% (**58.44%**) | **47.96%** | 21.35% / 9.77% |

---

## Installation

This repository is managed with [`uv`](https://docs.astral.sh/uv/) (Python 3.13+, CUDA 13 JAX by default).

```bash
# Install uv if needed:
# curl -LsSf https://astral.sh/uv/install.sh | sh

git clone https://github.com/4rtemi5/sinter-ssl.git
cd sinter-ssl
uv sync --dev
```

### Datasets

Datasets are loaded via Hugging Face `datasets` and cached locally under `./data` (override with `SSL_DATA_DIR`):

- **CIFAR-10 / CIFAR-100 / CUB-200-2011:** download automatically on first run.
- **ImageNet-1k (`ILSVRC/imagenet-1k`):** gated on Hugging Face. Request access on the dataset page and log in once with `uv run hf auth login`.

---

## Pretrained Weights (Safetensors / Hugging Face)

All evaluation CLIs (`sinter-eval`, `scripts/*.py`) and checkpoint souping natively load both self-contained **`.safetensors`** files (with embedded architecture metadata) and local `.pkl` checkpoints, including direct **`hf://`** URIs:

| Model | Checkpoint File (`4rtemi5/sinter-ssl`) | IN-1k Aug / Frozen Probe | IN-1k 20-NN (Raw / Power-ZCA) | CUB-200 Zero-Shot CorLoc@0.5 | CUB-200 Frozen Transfer (Crop / Full) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **ViT-S/16 (200-ep EMA)** *(primary)* | `hf://4rtemi5/sinter-ssl/sinter_ssl_vits16_in1k_ep200_ema.safetensors` | **71.16%** / **70.13%** *(70.18% dual)* | 55.50% / **64.25%** | **85.33%** *(93.41% AUROC)* | 61.10% / 57.97% *(aug: **63.03%** / **57.82%**)* |
| **ViT-S/16 (`{180,190,200}` Soup)** | `hf://4rtemi5/sinter-ssl/sinter_ssl_vits16_in1k_soup_180_190_200.safetensors` | — / 70.09% *(70.16% dual)* | **55.56%** / 64.17% | 85.02% *(93.39% AUROC)* | **61.22%** / **58.44%** |

```python
import jax.numpy as jnp
from configs.in1k import get_config
from src.checkpointing import (
    apply_checkpoint_metadata_to_config,
    build_model_from_config,
    load_checkpoint,
)

variables, meta = load_checkpoint(
    "hf://4rtemi5/sinter-ssl/sinter_ssl_vits16_in1k_ep200_ema.safetensors",
    weights_only=True,
)
cfg = apply_checkpoint_metadata_to_config(get_config(), meta)
model = build_model_from_config(cfg, params_hint=variables["params"])
```

To export your own trained `.pkl` checkpoint into a clean, path-sanitized `.safetensors` file (with bit-exact verification):

```bash
uv run python scripts/export_safetensors.py \
  --input path/to/vit_small_imagenet-1k_ssl_model_weight_ema.pkl \
  --output path/to/sinter_ssl_vits16_in1k_ep200_ema.safetensors
```

---

## Reproducing Paper Experiments

Every preset in `configs/` (`in1k`, `cifar10`, `cifar100`, `cub200`) encodes the exact hyperparameters and augmentation schedules from the paper, and the runner scripts reproduce training, float64 manifold souping, zero-leakage probing/retrieval, and online-augmented probing end-to-end.

### 1. ImageNet-1k ViT-S/16 (200 Epochs, 1× 32 GB GPU)

```bash
# Fast GPU smoke test (4 steps/epoch + soup + eval):
SMOKE_STEPS=4 bash scripts/train_imagenet1k.sh smoke

# Full 200-epoch pretraining + {180, 190, 200} manifold soup + full evaluation suite:
bash scripts/train_imagenet1k.sh run

# Or invoke the CLI directly (all ImageNet-1k hyperparameters are built into configs/in1k.py):
uv run sinter-train --config in1k
```

### 2. CIFAR-10 & CIFAR-100 (200 Epochs, ViT-T/4 & ViT-S/4)

```bash
# Smoke test:
SMOKE_STEPS=4 bash scripts/train_cifar.sh smoke

# Full 4-model CIFAR-100 + CIFAR-10 campaign (ViT-T/4 & ViT-S/4) + soups + evaluations:
bash scripts/train_cifar.sh run

# Single run directly via CLI (e.g. CIFAR-100 ViT-T/4):
uv run sinter-train --config cifar100 \
  --arch vit_tiny --mlp_head_hidden_dim 1024 --vit_drop_path 0.08 \
  --n_global_crops 4 --n_local_crops 8
```

### 3. CUB-200-2011 (200 Epochs From Scratch: Full-Scene & BBox-Cropped)

```bash
# Smoke test:
SMOKE_STEPS=4 bash scripts/train_cub200.sh smoke

# Full-scene (uncropped) + bbox-cropped 200-epoch training + soups + evaluations:
bash scripts/train_cub200.sh run
```

### 4. Standalone Evaluation, Souping, Localization & Audits

```bash
# Float64 manifold-projected milestone weight soup (re-applies WS + encoder_norm pinning):
uv run python scripts/soup_checkpoints.py \
  --inputs ckpt_ep180.pkl ckpt_ep190.pkl ckpt_ep200.pkl \
  --output ckpt_soup_180_190_200.pkl

# Zero-leakage multi-readout benchmark (100%/10%/1% probes, raw/Power-ZCA k-NN, NCM, CUB Loc):
uv run python scripts/eval_benchmark.py \
  --weights path/to/vit_small_imagenet-1k_ssl_model_weight_ema.pkl \
  --labels in1k_vits_200ep --config in1k \
  --readouts "b1_cert,b1_cls_cert,b4_cert,b4_cls_cert,b4_cls_dual" \
  --output_json output/eval_results/in1k_eval.json \
  --output_md output/eval_results/in1k_eval.md

# Online-augmented linear probe (90 ep on IN-1k / CUB-200; 60 ep on CIFAR):
uv run python scripts/linear_probe_aug.py \
  --config in1k --weights path/to/ema.pkl \
  --pooling cls_dual --n_last_blocks 4 \
  --probe_epochs 90 --probe_lrs "0.01,0.02,0.05,0.1" --probe_wds "0.0,1e-4"

# Zero-shot CUB-200-2011 dense localization (exact Table 4, with train-split threshold selection):
uv run python scripts/eval_dense_localization.py \
  --weights path/to/vit_small_imagenet-1k_ssl_model_weight_ema.pkl \
  --select_thresholds_on_train \
  --output_json output/eval_results/cub200_localization.json

# Standalone k-NN / NCM evaluator (with optional Power-ZCA whitening & PCA visualizations):
uv run sinter-eval path/to/ema.pkl --config_name in1k \
  --pooling cls_certainty --n_last_blocks 4 \
  --knn_whitening zca --knn_zca_power 0.75 --knn_metric cosine --knn_weighting temperature

# Empirical bfloat16 Softmax-Collapse & logit-margin audit (Barron, arXiv:2610.31642):
uv run python scripts/audit_barron_margins.py \
  --weights path/to/ema.pkl --config in1k

# Appendix D Semi-SL & dead-stream / OOD abstention benchmark:
uv run python scripts/semisl_train_eval.py \
  --config cifar100 --weights path/to/cifar100_ema.pkl \
  --method proto_trimodal --label_fraction 0.01
```

### 5. Running the Test Suite

All unit and integration tests run cleanly on CPU without requiring dataset downloads:

```bash
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" uv run pytest -v
```

---

## Repository Layout

```text
sinter-ssl/
├── configs/
│   ├── in1k.py                      # ImageNet-1k ViT-S/16 200-ep 24-crop preset
│   ├── cifar10.py                   # CIFAR-10 ViT-S/4 (and ViT-T/4) 200-ep preset
│   ├── cifar100.py                  # CIFAR-100 ViT-S/4 (and ViT-T/4) 200-ep preset
│   └── cub200.py                    # CUB-200-2011 ViT-S/16 200-ep preset (full & bbox)
├── src/
│   ├── vit.py                       # Sinter-SSL ViT (directional [CLS], isolated cls_norm, certainty pool, RoI head)
│   ├── barron_softmax.py            # Collapse-free Barron softmax / log_softmax / CE / BCE (arXiv:2610.31642)
│   ├── base_config.py               # Master Config & AugmentationConfig dataclasses
│   ├── augmentations.py             # Pure-JAX uint8 multi-crop augmentations with exact crop areas & boxes
│   ├── dataset.py                   # Hugging Face + tf.data caching (aspect-preserving canvas, valid_hw)
│   ├── step.py                      # SPMD update_step, micro-batched encoder, encoder_norm-detached RoI
│   ├── trainer.py                   # Training loop, DropPath/RoI ramps, passive EMA, checkpointing & resume
│   ├── training_utils.py            # Universal WS (+ WS-SA), encoder_norm pinning, decoupled clipping, RMS cap
│   ├── checkpointing.py             # Atomic .safetensors / .pkl + hf:// I/O & float64 manifold soup
│   ├── online_eval.py               # Live/EMA validation monitor (1-NN, 20-NN, LOO-NCM, LOO-Ridge)
│   ├── eval.py                      # Standalone k-NN / NCM / PCA evaluation runner
│   ├── metric_utils.py              # Power-ZCA whitening, LazyAffineGallery, k-NN, NCM, LOO-Ridge
│   ├── semisl.py                    # Within-class ZCA sub-prototypes, Barron GMM, tri-modal abstention
│   ├── plotting_utils.py            # 3D PCA embedding snapshots & rotation videos
│   ├── lrf.py                       # Exponential Learning Rate Finder
│   ├── tracking.py                  # Local Trackio experiment & trace logging
│   └── loss/
│       ├── certainty.py             # Bounded-asymptote radial gate (maxent_half), crop area & SNR certainty
│       ├── soft_ssl.py              # Spatial grain sintering loss (L_spatial) with tiled lax.scan
│       ├── cls_ssl.py               # Directional [CLS] LOO loss (L_CLS) & quantile-capped variance shield
│       ├── roi_align.py             # Zero-radial-force 1-homogeneous tangent RoI correspondence (L_RoI)
│       ├── distill_scan.py          # Constant-memory K-chunked checkpointed star-graph reductions
│       └── calibration.py           # Exact equilibrium student-t star calibration
├── scripts/
│   ├── train_imagenet1k.sh          # Flagship ImageNet-1k runner (smoke | lrf | run | eval)
│   ├── train_cifar.sh               # CIFAR-10 & CIFAR-100 runner (smoke | run | eval)
│   ├── train_cub200.sh              # CUB-200-2011 full & bbox runner (smoke | run | eval)
│   ├── eval_benchmark.py            # Unified zero-leakage multi-readout benchmark suite
│   ├── linear_probe.py              # Frozen multi-head (LR, WD) linear probe (100% / 10% / 1%)
│   ├── linear_probe_aug.py          # Online-augmented linear probe (DINO / MoCo v3 protocol)
│   ├── eval_dense_localization.py   # Zero-shot CUB-200 localization (radial energy, [CLS] attn, TokenCut)
│   ├── soup_checkpoints.py          # Float64 manifold-projected checkpoint souping CLI
│   ├── export_safetensors.py        # Export sanitized .safetensors checkpoints & push to HF Hub
│   ├── audit_barron_margins.py      # Empirical bfloat16 softmax-collapse margin audit
│   └── semisl_train_eval.py         # Appendix D Semi-SL & dead-stream / OOD abstention suite
├── tests/                           # CPU unit & integration test suite
├── assets/                          # README visualizations
├── main_ssl.py                      # Training & LRF CLI (`sinter-train`)
└── main_eval.py                     # Standalone evaluation CLI (`sinter-eval`)
```

---

## License

Copyright © 2026 **Raphael Pisoni**.

The Sinter-SSL source code (and associated pretrained weights) is **dual-licensed**:

1. **Open-Source License (GNU AGPLv3 or later — `AGPL-3.0-or-later`):** Free for academic research, personal projects, and open-source use under the terms of the GNU Affero General Public License, version 3 or (at your option) any later version — see [`LICENSE`](LICENSE). All source files carry `SPDX-License-Identifier: AGPL-3.0-or-later`.
2. **Commercial License:** If you wish to use Sinter-SSL in proprietary or closed-source commercial software (or network services) without AGPLv3 obligations, separate commercial licenses are available via [pisoni.ai](https://www.pisoni.ai).

---

## Citation

If you find Sinter-SSL useful in your research, please cite:

```bibtex
@misc{pisoni2026sinter,
  author       = {Raphael Pisoni},
  title        = {Sinter-SSL: Teacher-Free Self-Supervised Visual Representation Learning via Euclidean Grain Compression},
  year         = {2026},
  doi          = {10.5281/zenodo.25292695},
  howpublished = {\url{https://pisoni.ai/Sinter-SSL.pdf}},
  note         = {Blog post: \url{https://pisoni.ai/posts/sinter-ssl/}, Code: \url{https://github.com/4rtemi5/sinter-ssl}, Weights: \url{https://huggingface.co/4rtemi5/sinter-ssl}}
}
```
