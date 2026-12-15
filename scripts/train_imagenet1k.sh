#!/usr/bin/env bash
# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

# Flagship ImageNet-1k ViT-S/16 (224x224, 200 Epochs, 24-View Multi-Crop) Sinter-SSL Runner
#
# Reproduces the paper's flagship single-GPU (1x 32 GB RTX 5090, ~25.3 GiB VRAM) ImageNet-1k run,
# float64 manifold-projected endgame milestone soup (ep180, ep190, ep200), zero-leakage benchmark
# suite (100%/10%/1% probes, raw/ZCA k-NN, NCM, CUB-200 localization), and online-augmented probe.
#
# Usage:
#   SMOKE_STEPS=4 bash scripts/train_imagenet1k.sh smoke      # Live VRAM + soup + eval smoke
#   LRF_STEPS=50  bash scripts/train_imagenet1k.sh lrf        # Exponential LR range finder
#   bash scripts/train_imagenet1k.sh run                      # Full 200-epoch training + soup + eval
#   bash scripts/train_imagenet1k.sh eval <ckpt.pkl> [label] [soup_ckpt.pkl]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export SSL_SHUFFLE_BUFFER="${SSL_SHUFFLE_BUFFER:-30000}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_sinter_ssl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "$JAX_COMPILATION_CACHE_DIR" logs checkpoints output output/eval_results

SEED="${SINTER_SEED:-42}"
EPOCHS="${EPOCHS:-200}"
TRACKIO_PROJ="${TRACKIO_PROJECT:-sinter-ssl}"

MODE="${1:-smoke}"
if [ $# -gt 0 ]; then
  shift
fi

TEE_FLAGS=()
if [[ " $* " == *" --resume_from "* || " $* " == *" --resume_from="* ]]; then
  TEE_FLAGS=(-a)
fi

run_in1k_eval_suite() {
  local ckpt="$1"
  local name="$2"
  local soup_ckpt="${3:-}"
  local probe_ep="${PROBE_EPOCHS:-90}"
  local eval_max_b="${EVAL_MAX_BATCHES:-0}"
  local cub_max_s="${CUB_MAX_SAMPLES:-0}"

  local weights_arr=("$ckpt")
  local labels_arr=("$name")
  if [ -n "$soup_ckpt" ] && [ -f "$soup_ckpt" ]; then
    weights_arr+=("$soup_ckpt")
    labels_arr+=("${name}-soup180-190-200")
  fi

  echo "=== [$(date '+%F %T')] EVALUATE IMAGENET-1K BENCHMARK ($name) ==="
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.70 uv run python scripts/eval_benchmark.py \
    --weights "${weights_arr[@]}" --labels "${labels_arr[@]}" --config in1k \
    --batch_size 512 --probe_solve_batch_size 2048 --probe_epochs "$probe_ep" \
    --readouts "b1_cert,b1_cls_cert,b4_cert,b4_cls_cert,b4_cls_dual" \
    --eval_localization True --cub_max_samples "$cub_max_s" \
    --max_batches "$eval_max_b" --seed "$SEED" \
    --use_trackio True --trackio_project "$TRACKIO_PROJ" \
    --run_name "eval-${name}" \
    --title "ImageNet-1k ViT-S/16 200-Epoch Sinter-SSL Benchmark ($name)" \
    --output_json "output/eval_results/sinter_${name}.json" \
    --output_md "output/eval_results/sinter_${name}.md" \
    2>&1 | tee -a "logs/${name}.log"

  local best_aug_ckpt="$ckpt"
  if [ -n "$soup_ckpt" ] && [ -f "$soup_ckpt" ] && [ -f "output/eval_results/sinter_${name}.json" ]; then
    best_aug_ckpt="$(uv run python -c '
import json, sys
p, c_fin, n_fin, c_soup, n_soup = sys.argv[1:6]
d = json.load(open(p))
v_fin = d.get(n_fin, {}).get("best_train_val_top1", -1.0)
v_soup = d.get(n_soup, {}).get("best_train_val_top1", -1.0)
print(c_soup if v_soup > v_fin else c_fin)
' "output/eval_results/sinter_${name}.json" "$ckpt" "$name" "$soup_ckpt" "${name}-soup180-190-200")"
  fi

  echo "=== [$(date '+%F %T')] ONLINE-AUG PROBE b4_cls_dual ($name -> $best_aug_ckpt) ==="
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.50 uv run python scripts/linear_probe_aug.py \
    --config in1k --weights "$best_aug_ckpt" --arch vit_small --vit_patch_size 16 \
    --use_cls_token True --cls_mask_patch_queries True --pooling cls_dual --n_last_blocks 4 \
    --pos_embed_interpolate True --center_crop True --ce_mode barron \
    --val_split_fraction 0.10 --batch_size 512 --probe_epochs "$probe_ep" \
    --probe_lrs "0.01,0.02,0.05,0.1" --probe_wds "0.0,1e-4" \
    --max_batches "$eval_max_b" --seed "$SEED" \
    --use_trackio True --trackio_project "$TRACKIO_PROJ" \
    --run_name "probe-aug-b4-cls-dual-${name}" \
    --output_json "output/eval_results/probe_aug_b4_cls_dual_${name}.json" \
    2>&1 | tee -a "logs/${name}.log"
}

if [ "$MODE" = "smoke" ]; then
  STEPS="${SMOKE_STEPS:-4}"
  NAME="${NAME_OVERRIDE:-in1k-vits-smoke}"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/$NAME.log"
  uv run sinter-train --config in1k --seed "$SEED" \
    --epochs 2 --warmup_epochs 1 --vit_drop_path_ramp_epochs 1 \
    --max_steps_per_epoch "$STEPS" \
    --checkpoint_milestones "1,2" --save_final_checkpoint True --save_latest_checkpoint False \
    --use_trackio False \
    --checkpoint_dir "./checkpoints/$NAME" --output_dir "./output/$NAME" \
    "$@" 2>&1 | tee "logs/$NAME.log"

  CKPT="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_final.pkl"
  SOUP_SMOKE="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_soup_1_2.pkl"
  uv run python scripts/soup_checkpoints.py \
    --inputs \
      "./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_ep001.pkl" \
      "./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_ep002.pkl" \
    --output "$SOUP_SMOKE" 2>&1 | tee -a "logs/$NAME.log"

  XLA_PYTHON_CLIENT_MEM_FRACTION=0.50 uv run python scripts/eval_benchmark.py \
    --weights "$CKPT" "$SOUP_SMOKE" \
    --labels "smoke_in1k_final" "smoke_in1k_soup" --config in1k \
    --batch_size 256 --probe_epochs 2 --readouts "b4_cls_dual" \
    --eval_localization True --cub_max_samples 32 --max_batches 2 \
    --resume_json False --use_trackio False \
    --output_json "output/eval_results/in1k_smoke.json" \
    --output_md "output/eval_results/in1k_smoke.md" \
    2>&1 | tee -a "logs/$NAME.log"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/$NAME.log" \
    "output/eval_results/in1k_smoke.json" "output/eval_results/in1k_smoke.md"
  echo "=== IN1K SINTER-SSL SMOKE PASSED ==="
elif [ "$MODE" = "lrf" ]; then
  STEPS="${LRF_STEPS:-50}"
  NAME="${NAME_OVERRIDE:-in1k-vits-lrf}"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/$NAME.log"
  uv run sinter-train --config in1k --seed "$SEED" \
    --lrf --lrf_steps "$STEPS" --lrf_min_lr 1e-5 --lrf_max_lr 3e-2 \
    --use_trackio False \
    --checkpoint_dir "./checkpoints/$NAME" --output_dir "./output/$NAME" \
    "$@" 2>&1 | tee "logs/$NAME.log"
elif [ "$MODE" = "run" ] || [ "$MODE" = "run200" ]; then
  NAME="${NAME_OVERRIDE:-in1k-vits-${EPOCHS}ep}"
  uv run sinter-train --config in1k --seed "$SEED" --epochs "$EPOCHS" \
    --trackio_project "$TRACKIO_PROJ" --run_name "$NAME" --run_group "in1k-vits-200ep" \
    --trackio_pca_every_epochs "${TRACKIO_PCA_EVERY_EPOCHS:-5}" \
    --checkpoint_dir "./checkpoints/$NAME" --output_dir "./output/$NAME" \
    "$@" 2>&1 | tee "${TEE_FLAGS[@]}" "logs/$NAME.log"

  if ! tail -n 50 "logs/$NAME.log" | grep -q "Training complete!"; then
    echo "Training did not complete cleanly (see logs/$NAME.log); skipping post-run evaluation." >&2
    exit 1
  fi

  CKPT="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_final.pkl"
  [ -f "$CKPT" ] || CKPT="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema.pkl"

  SOUP_CKPT=""
  EP180="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_ep180.pkl"
  EP190="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_ep190.pkl"
  EP200="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_ep200.pkl"
  if [ -f "$EP180" ] && [ -f "$EP190" ] && [ -f "$EP200" ]; then
    SOUP_CKPT="./checkpoints/$NAME/vit_small_imagenet-1k_ssl_model_weight_ema_soup_180_190_200.pkl"
    uv run python scripts/soup_checkpoints.py \
      --inputs "$EP180" "$EP190" "$EP200" \
      --output "$SOUP_CKPT" 2>&1 | tee -a "logs/$NAME.log"
  fi

  run_in1k_eval_suite "$CKPT" "$NAME" "$SOUP_CKPT"
elif [ "$MODE" = "eval" ]; then
  CKPT_ARG="${1:?Usage: bash scripts/train_imagenet1k.sh eval <ckpt.pkl> [label] [soup_ckpt.pkl]}"
  LABEL_ARG="${2:-in1k-vits-${EPOCHS}ep}"
  SOUP_ARG="${3:-}"
  run_in1k_eval_suite "$CKPT_ARG" "$LABEL_ARG" "$SOUP_ARG"
else
  echo "Unknown mode: $MODE (expected smoke | lrf | run | eval)" >&2
  exit 2
fi
