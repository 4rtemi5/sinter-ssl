#!/usr/bin/env bash
# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

# CUB-200-2011 (224x224, 200 Epochs, ViT-S/16) Sinter-SSL Campaign (Full-Scene & BBox-Cropped)
#
# Reproduces both CUB-200-2011 200-epoch from-scratch models (full-scene uncropped and
# bbox-cropped), builds float64 manifold soups (ep180, ep190, ep200), runs the zero-leakage
# benchmark + CUB-200 dense localization suite, and evaluates online-augmented linear probes.
#
# Usage:
#   SMOKE_STEPS=4 bash scripts/train_cub200.sh smoke
#   bash scripts/train_cub200.sh run
#   bash scripts/train_cub200.sh eval
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export SSL_SHUFFLE_BUFFER="${SSL_SHUFFLE_BUFFER:-6000}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_sinter_ssl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"

mkdir -p "$JAX_COMPILATION_CACHE_DIR" logs checkpoints output output/eval_results

EPOCHS="${SINTER_CUB_EPOCHS:-200}"
PROBE_EPOCHS="${SINTER_CUB_PROBE_EPOCHS:-90}"
SEED="${SINTER_SEED:-42}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-0}"
CUB_LOC_SAMPLES="${CUB_LOC_SAMPLES:-0}"
TRACKIO_PROJ="${TRACKIO_PROJECT:-sinter-ssl}"
USE_TRACKIO="${USE_TRACKIO:-True}"
CUB_DS_TAG="caltech-ucsd-birds-200-2011"

resolve_ckpt() {
  local name="$1"
  local fin="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_final.pkl"
  local best="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema.pkl"
  [ -f "$fin" ] && echo "$fin" || echo "$best"
}

build_soup() {
  local name="$1"
  local ep180="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_ep180.pkl"
  local ep190="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_ep190.pkl"
  local ep200="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_ep200.pkl"
  local soup="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_soup_180_190_200.pkl"
  if [ -f "$ep180" ] && [ -f "$ep190" ] && [ -f "$ep200" ]; then
    uv run python scripts/soup_checkpoints.py \
      --inputs "$ep180" "$ep190" "$ep200" --output "$soup" >&2
  fi
  [ -f "$soup" ] && echo "$soup" || echo ""
}

select_val_best_ckpt() {
  local eval_json="$1" ckpt_fin="$2" lbl_fin="$3" ckpt_soup="$4" lbl_soup="$5"
  if [ -n "$ckpt_soup" ] && [ -f "$ckpt_soup" ] && [ -f "$eval_json" ]; then
    uv run python -c '
import json, sys
p, c_fin, n_fin, c_soup, n_soup = sys.argv[1:6]
d = json.load(open(p))
v_fin = d.get(n_fin, {}).get("best_train_val_top1", -1.0)
v_soup = d.get(n_soup, {}).get("best_train_val_top1", -1.0)
print(c_soup if v_soup > v_fin else c_fin)
' "$eval_json" "$ckpt_fin" "$lbl_fin" "$ckpt_soup" "$lbl_soup"
  else
    echo "$ckpt_fin"
  fi
}

train_cub_arm() {
  local name="$1"
  shift
  local latest_ckpt="checkpoints/$name/vit_small_${CUB_DS_TAG}_ssl_model_weight_latest.pkl"
  local resume_args=() tee_flags=()
  if [ -f "$latest_ckpt" ]; then
    echo "=== [$(date '+%F %T')] RESUME $name FROM $latest_ckpt ==="
    resume_args=(--resume_from "$latest_ckpt")
    tee_flags=(-a)
  else
    echo "=== [$(date '+%F %T')] TRAIN $name ==="
  fi
  uv run sinter-train --config cub200 --epochs "$EPOCHS" --seed "$SEED" \
    --checkpoint_every_epochs 50 --checkpoint_milestones "50,100,120,140,150,165,180,190,200" \
    --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
    --trackio_pca_every_epochs 10 --run_name "$name" --run_group "cub200-200ep" \
    --checkpoint_dir "./checkpoints/$name" --output_dir "./output/$name" \
    "${resume_args[@]}" "$@" 2>&1 | tee "${tee_flags[@]}" "logs/${name}.log"
}

run_cub_online_aug_probe() {
  local tag="$1" ckpt="$2" bbox="$3" bsz="$4" canv="$5"
  echo "=== [$(date '+%F %T')] CUB ONLINE-AUG PROBE $tag ($ckpt) ==="
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.50 uv run python scripts/linear_probe_aug.py \
    --config cub200 --weights "$ckpt" --arch vit_small --vit_patch_size 16 \
    --img_size 224 --base_size "$bsz" --preserve_aspect_canvas "$canv" \
    --use_bbox_crop "$bbox" --use_cls_token True --cls_mask_patch_queries True \
    --pooling cls_dual --n_last_blocks 4 --pos_embed_interpolate True \
    --center_crop True --ce_mode barron --val_split_fraction 0.10 \
    --batch_size 128 --probe_epochs "$PROBE_EPOCHS" \
    --probe_lrs "0.01,0.02,0.05,0.1,0.2" --probe_wds "0.0,1e-4,1e-3,1e-2,3e-2" \
    --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
    --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
    --run_name "probe-aug-${tag}" \
    --output_json "output/eval_results/probe_aug_${tag}.json" \
    2>&1 | tee "logs/probe-aug-${tag}.log"
}

MODE="${1:-run}"
CUB_FULL_NAME="cub200-vits16-${EPOCHS}ep-full"
CUB_BBOX_NAME="cub200-vits16-${EPOCHS}ep-bbox"

if [ "$MODE" = "smoke" ]; then
  STEPS="${SMOKE_STEPS:-4}"
  NAME="cub200-sinter-smoke"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/${NAME}.log"
  uv run sinter-train --config cub200 --use_bbox_crop False \
    --epochs 2 --warmup_epochs 1 --vit_drop_path_ramp_epochs 1 \
    --max_steps_per_epoch "$STEPS" --checkpoint_milestones "1,2" \
    --use_trackio False \
    --checkpoint_dir "./checkpoints/$NAME" --output_dir "./output/$NAME" \
    2>&1 | tee "logs/${NAME}.log"
  CKPT=$(resolve_ckpt "$NAME")
  SOUP="./checkpoints/$NAME/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_soup_1_2.pkl"
  uv run python scripts/soup_checkpoints.py \
    --inputs \
      "./checkpoints/$NAME/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_ep001.pkl" \
      "./checkpoints/$NAME/vit_small_${CUB_DS_TAG}_ssl_model_weight_ema_ep002.pkl" \
    --output "$SOUP"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
    --weights "$CKPT" "$SOUP" --labels "smoke_cub_final" "smoke_cub_soup" \
    --config cub200 --img_size 224 --base_size 256 --use_bbox_crop False \
    --batch_size 64 --probe_epochs 2 --readouts "b4_cls_dual" \
    --eval_localization True --cub_max_samples 16 --max_batches 2 \
    --resume_json False --use_trackio False \
    --output_json "output/eval_results/cub200_smoke.json" \
    --output_md "output/eval_results/cub200_smoke.md"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/${NAME}.log" \
    "output/eval_results/cub200_smoke.json" "output/eval_results/cub200_smoke.md"
  echo "=== CUB-200 SINTER-SSL SMOKE PASSED ==="
  exit 0
fi

if [ "$MODE" = "run" ]; then
  train_cub_arm "$CUB_FULL_NAME" --use_bbox_crop False --base_size 256 --preserve_aspect_canvas 352
  train_cub_arm "$CUB_BBOX_NAME" --use_bbox_crop True --base_size 299 --preserve_aspect_canvas 384
elif [ "$MODE" != "eval" ]; then
  echo "Unknown mode: $MODE (expected smoke | run | eval)" >&2
  exit 2
fi

CUB_FULL_CKPT=$(resolve_ckpt "$CUB_FULL_NAME")
CUB_FULL_SOUP=$(build_soup "$CUB_FULL_NAME")
CUB_BBOX_CKPT=$(resolve_ckpt "$CUB_BBOX_NAME")
CUB_BBOX_SOUP=$(build_soup "$CUB_BBOX_NAME")

FULL_W=("$CUB_FULL_CKPT"); FULL_L=("CUB_full")
[ -n "$CUB_FULL_SOUP" ] && FULL_W+=("$CUB_FULL_SOUP") && FULL_L+=("CUB_full_soup")

XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
  --weights "${FULL_W[@]}" --labels "${FULL_L[@]}" \
  --config cub200 --img_size 224 --base_size 256 --use_bbox_crop False \
  --batch_size 256 --probe_epochs "$PROBE_EPOCHS" \
  --readouts "b1_cert,b1_dual,b1_cls_cert,b4_cert,b4_dual,b4_cls_cert,b4_cls_dual" \
  --eval_localization True --cub_max_samples "$CUB_LOC_SAMPLES" \
  --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
  --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
  --run_name "cub200-${EPOCHS}ep-full-eval" \
  --title "CUB-200-2011 Full-Scene ${EPOCHS}-Epoch Sinter-SSL Benchmark" \
  --output_json "output/eval_results/cub200_${EPOCHS}ep_full.json" \
  --output_md "output/eval_results/cub200_${EPOCHS}ep_full.md"

BBOX_W=("$CUB_BBOX_CKPT"); BBOX_L=("CUB_bbox")
[ -n "$CUB_BBOX_SOUP" ] && BBOX_W+=("$CUB_BBOX_SOUP") && BBOX_L+=("CUB_bbox_soup")

XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
  --weights "${BBOX_W[@]}" --labels "${BBOX_L[@]}" \
  --config cub200 --img_size 224 --base_size 299 --use_bbox_crop True \
  --batch_size 256 --probe_epochs "$PROBE_EPOCHS" \
  --readouts "b1_cert,b1_dual,b1_cls_cert,b4_cert,b4_dual,b4_cls_cert,b4_cls_dual" \
  --eval_localization False --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
  --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
  --run_name "cub200-${EPOCHS}ep-bbox-eval" \
  --title "CUB-200-2011 BBox-Cropped ${EPOCHS}-Epoch Sinter-SSL Benchmark" \
  --output_json "output/eval_results/cub200_${EPOCHS}ep_bbox.json" \
  --output_md "output/eval_results/cub200_${EPOCHS}ep_bbox.md"

BEST_FULL=$(select_val_best_ckpt "output/eval_results/cub200_${EPOCHS}ep_full.json" \
  "$CUB_FULL_CKPT" "CUB_full" "$CUB_FULL_SOUP" "CUB_full_soup")
BEST_BBOX=$(select_val_best_ckpt "output/eval_results/cub200_${EPOCHS}ep_bbox.json" \
  "$CUB_BBOX_CKPT" "CUB_bbox" "$CUB_BBOX_SOUP" "CUB_bbox_soup")

run_cub_online_aug_probe "b4_cls_dual_${CUB_FULL_NAME}" "$BEST_FULL" "False" "256" "352"
run_cub_online_aug_probe "b4_cls_dual_${CUB_BBOX_NAME}" "$BEST_BBOX" "True" "299" "384"
