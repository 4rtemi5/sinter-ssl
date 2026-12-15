#!/usr/bin/env bash
# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

# CIFAR-100 & CIFAR-10 (32x32, 200 Epochs) Sinter-SSL Campaign (ViT-T/4 & ViT-S/4)
#
# Reproduces all four 200-epoch CIFAR models from the paper, builds float64 manifold soups
# (ep180, ep190, ep200), runs the zero-leakage benchmark suite, and evaluates online-augmented
# linear probes on the train_val-selected checkpoint.
#
# Usage:
#   SMOKE_STEPS=4 bash scripts/train_cifar.sh smoke
#   bash scripts/train_cifar.sh run
#   bash scripts/train_cifar.sh eval
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-131072}"
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-/tmp/jax_cache_sinter_ssl}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.85}"

mkdir -p "$JAX_COMPILATION_CACHE_DIR" logs checkpoints output output/eval_results

EPOCHS="${SINTER_CIFAR_EPOCHS:-200}"
PROBE_EPOCHS="${SINTER_CIFAR_PROBE_EPOCHS:-60}"
SEED="${SINTER_SEED:-42}"
EVAL_MAX_BATCHES="${EVAL_MAX_BATCHES:-0}"
CUB_LOC_SAMPLES="${CUB_LOC_SAMPLES:-1000}"
EVAL_LOCALIZATION="${EVAL_LOCALIZATION:-True}"
TRACKIO_PROJ="${TRACKIO_PROJECT:-sinter-ssl}"
USE_TRACKIO="${USE_TRACKIO:-True}"

resolve_ckpt() {
  local name="$1" arch="$2" ds_tag="$3"
  local fin="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema_final.pkl"
  local best="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema.pkl"
  [ -f "$fin" ] && echo "$fin" || echo "$best"
}

build_soup() {
  local name="$1" arch="$2" ds_tag="$3"
  local ep180="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema_ep180.pkl"
  local ep190="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema_ep190.pkl"
  local ep200="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema_ep200.pkl"
  local soup="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_ema_soup_180_190_200.pkl"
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

train_cifar_arm() {
  local name="$1" cfg="$2" ds_tag="$3" arch="$4"
  shift 4
  local latest_ckpt="checkpoints/$name/${arch}_${ds_tag}_ssl_model_weight_latest.pkl"
  local resume_args=() tee_flags=()
  if [ -f "$latest_ckpt" ]; then
    echo "=== [$(date '+%F %T')] RESUME $name FROM $latest_ckpt ==="
    resume_args=(--resume_from "$latest_ckpt")
    tee_flags=(-a)
  else
    echo "=== [$(date '+%F %T')] TRAIN $name ($cfg / $arch) ==="
  fi
  uv run sinter-train --config "$cfg" --arch "$arch" --epochs "$EPOCHS" --seed "$SEED" \
    --checkpoint_every_epochs 50 --checkpoint_milestones "50,100,150,165,180,190,200" \
    --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
    --trackio_pca_every_epochs 10 --run_name "$name" --run_group "cifar-200ep" \
    --checkpoint_dir "./checkpoints/$name" --output_dir "./output/$name" \
    "${resume_args[@]}" "$@" 2>&1 | tee "${tee_flags[@]}" "logs/${name}.log"
}

run_online_aug_probe() {
  local name="$1" cfg="$2" arch="$3" ckpt="$4"
  echo "=== [$(date '+%F %T')] ONLINE-AUG PROBE $name ($ckpt) ==="
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.50 uv run python scripts/linear_probe_aug.py \
    --config "$cfg" --weights "$ckpt" --arch "$arch" --vit_patch_size 4 \
    --use_cls_token True --cls_mask_patch_queries True --pooling cls_dual --n_last_blocks 4 \
    --pos_embed_interpolate True --center_crop True --ce_mode barron \
    --thumbnail_aug_mode pad_crop --val_split_fraction 0.10 \
    --batch_size 512 --probe_epochs "$PROBE_EPOCHS" \
    --probe_lrs "0.005,0.01,0.02,0.05,0.1" --probe_wds "0.0,1e-4,1e-3,1e-2,3e-2" \
    --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
    --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
    --run_name "probe-aug-${name}" \
    --output_json "output/eval_results/probe_aug_b4_cls_dual_${name}.json" \
    2>&1 | tee "logs/probe-aug-${name}.log"
}

MODE="${1:-run}"

C100_VITT_NAME="cifar100-vitt4-${EPOCHS}ep"
C100_VITS_NAME="cifar100-vits4-${EPOCHS}ep"
C10_VITT_NAME="cifar10-vitt4-${EPOCHS}ep"
C10_VITS_NAME="cifar10-vits4-${EPOCHS}ep"

if [ "$MODE" = "smoke" ]; then
  STEPS="${SMOKE_STEPS:-4}"
  NAME="cifar-sinter-smoke"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/${NAME}.log"
  uv run sinter-train --config cifar100 --arch vit_small \
    --epochs 2 --warmup_epochs 1 --vit_drop_path_ramp_epochs 1 \
    --max_steps_per_epoch "$STEPS" --checkpoint_milestones "1,2" \
    --use_trackio False \
    --checkpoint_dir "./checkpoints/$NAME" --output_dir "./output/$NAME" \
    2>&1 | tee "logs/${NAME}.log"
  CKPT=$(resolve_ckpt "$NAME" "vit_small" "cifar100")
  SOUP="./checkpoints/$NAME/vit_small_cifar100_ssl_model_weight_ema_soup_1_2.pkl"
  uv run python scripts/soup_checkpoints.py \
    --inputs \
      "./checkpoints/$NAME/vit_small_cifar100_ssl_model_weight_ema_ep001.pkl" \
      "./checkpoints/$NAME/vit_small_cifar100_ssl_model_weight_ema_ep002.pkl" \
    --output "$SOUP"
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
    --weights "$CKPT" "$SOUP" --labels "smoke_c100_final" "smoke_c100_soup" \
    --config cifar100 --probe_epochs 2 --readouts "b4_cls_dual" \
    --eval_localization False --max_batches 2 --resume_json False --use_trackio False \
    --output_json "output/eval_results/cifar_smoke.json" \
    --output_md "output/eval_results/cifar_smoke.md"
  rm -rf "./checkpoints/$NAME" "./output/$NAME" "logs/${NAME}.log" \
    "output/eval_results/cifar_smoke.json" "output/eval_results/cifar_smoke.md"
  echo "=== CIFAR SINTER-SSL SMOKE PASSED ==="
  exit 0
fi

if [ "$MODE" = "run" ]; then
  train_cifar_arm "$C100_VITT_NAME" "cifar100" "cifar100" "vit_tiny" \
    --mlp_head_hidden_dim 1024 --vit_drop_path 0.08 --n_global_crops 4 --n_local_crops 8
  train_cifar_arm "$C100_VITS_NAME" "cifar100" "cifar100" "vit_small" \
    --mlp_head_hidden_dim 2048 --vit_drop_path 0.10 --n_global_crops 4 --n_local_crops 10
  train_cifar_arm "$C10_VITT_NAME" "cifar10" "cifar10" "vit_tiny" \
    --mlp_head_hidden_dim 1024 --vit_drop_path 0.08 --n_global_crops 4 --n_local_crops 8
  train_cifar_arm "$C10_VITS_NAME" "cifar10" "cifar10" "vit_small" \
    --mlp_head_hidden_dim 2048 --vit_drop_path 0.10 --n_global_crops 4 --n_local_crops 10
elif [ "$MODE" != "eval" ]; then
  echo "Unknown mode: $MODE (expected smoke | run | eval)" >&2
  exit 2
fi

C100_VITT_CKPT=$(resolve_ckpt "$C100_VITT_NAME" "vit_tiny" "cifar100")
C100_VITT_SOUP=$(build_soup "$C100_VITT_NAME" "vit_tiny" "cifar100")
C100_VITS_CKPT=$(resolve_ckpt "$C100_VITS_NAME" "vit_small" "cifar100")
C100_VITS_SOUP=$(build_soup "$C100_VITS_NAME" "vit_small" "cifar100")

C10_VITT_CKPT=$(resolve_ckpt "$C10_VITT_NAME" "vit_tiny" "cifar10")
C10_VITT_SOUP=$(build_soup "$C10_VITT_NAME" "vit_tiny" "cifar10")
C10_VITS_CKPT=$(resolve_ckpt "$C10_VITS_NAME" "vit_small" "cifar10")
C10_VITS_SOUP=$(build_soup "$C10_VITS_NAME" "vit_small" "cifar10")

C100_W=("$C100_VITT_CKPT"); C100_L=("C100_ViTT")
[ -n "$C100_VITT_SOUP" ] && C100_W+=("$C100_VITT_SOUP") && C100_L+=("C100_ViTT_soup")
C100_W+=("$C100_VITS_CKPT"); C100_L+=("C100_ViTS")
[ -n "$C100_VITS_SOUP" ] && C100_W+=("$C100_VITS_SOUP") && C100_L+=("C100_ViTS_soup")

XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
  --weights "${C100_W[@]}" --labels "${C100_L[@]}" --config cifar100 \
  --probe_epochs "$PROBE_EPOCHS" --readouts "b1_cert,b1_cls_cert,b4_cert,b4_cls_cert,b4_cls_dual" \
  --eval_localization "$EVAL_LOCALIZATION" --cub_max_samples "$CUB_LOC_SAMPLES" \
  --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
  --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
  --run_name "cifar100-${EPOCHS}ep-eval" \
  --title "CIFAR-100 ${EPOCHS}-Epoch Sinter-SSL Benchmark" \
  --output_json "output/eval_results/cifar100_${EPOCHS}ep.json" \
  --output_md "output/eval_results/cifar100_${EPOCHS}ep.md"

C10_W=("$C10_VITT_CKPT"); C10_L=("C10_ViTT")
[ -n "$C10_VITT_SOUP" ] && C10_W+=("$C10_VITT_SOUP") && C10_L+=("C10_ViTT_soup")
C10_W+=("$C10_VITS_CKPT"); C10_L+=("C10_ViTS")
[ -n "$C10_VITS_SOUP" ] && C10_W+=("$C10_VITS_SOUP") && C10_L+=("C10_ViTS_soup")

XLA_PYTHON_CLIENT_MEM_FRACTION=0.45 uv run python scripts/eval_benchmark.py \
  --weights "${C10_W[@]}" --labels "${C10_L[@]}" --config cifar10 \
  --probe_epochs "$PROBE_EPOCHS" --readouts "b1_cert,b1_cls_cert,b4_cert,b4_cls_cert,b4_cls_dual" \
  --eval_localization "$EVAL_LOCALIZATION" --cub_max_samples "$CUB_LOC_SAMPLES" \
  --max_batches "$EVAL_MAX_BATCHES" --seed "$SEED" \
  --use_trackio "$USE_TRACKIO" --trackio_project "$TRACKIO_PROJ" \
  --run_name "cifar10-${EPOCHS}ep-eval" \
  --title "CIFAR-10 ${EPOCHS}-Epoch Sinter-SSL Benchmark" \
  --output_json "output/eval_results/cifar10_${EPOCHS}ep.json" \
  --output_md "output/eval_results/cifar10_${EPOCHS}ep.md"

BEST_C100_VITT=$(select_val_best_ckpt "output/eval_results/cifar100_${EPOCHS}ep.json" \
  "$C100_VITT_CKPT" "C100_ViTT" "$C100_VITT_SOUP" "C100_ViTT_soup")
BEST_C100_VITS=$(select_val_best_ckpt "output/eval_results/cifar100_${EPOCHS}ep.json" \
  "$C100_VITS_CKPT" "C100_ViTS" "$C100_VITS_SOUP" "C100_ViTS_soup")
BEST_C10_VITT=$(select_val_best_ckpt "output/eval_results/cifar10_${EPOCHS}ep.json" \
  "$C10_VITT_CKPT" "C10_ViTT" "$C10_VITT_SOUP" "C10_ViTT_soup")
BEST_C10_VITS=$(select_val_best_ckpt "output/eval_results/cifar10_${EPOCHS}ep.json" \
  "$C10_VITS_CKPT" "C10_ViTS" "$C10_VITS_SOUP" "C10_ViTS_soup")

run_online_aug_probe "$C100_VITT_NAME" "cifar100" "vit_tiny" "$BEST_C100_VITT"
run_online_aug_probe "$C100_VITS_NAME" "cifar100" "vit_small" "$BEST_C100_VITS"
run_online_aug_probe "$C10_VITT_NAME" "cifar10" "vit_tiny" "$BEST_C10_VITT"
run_online_aug_probe "$C10_VITS_NAME" "cifar10" "vit_small" "$BEST_C10_VITS"
