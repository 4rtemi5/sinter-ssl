#!/usr/bin/env python
# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Export Sinter-SSL .pkl checkpoints to self-contained .safetensors and optionally push to Hugging Face Hub.

Examples:
  # Convert a .pkl checkpoint to a self-contained, path-sanitized .safetensors file:
  uv run python scripts/export_safetensors.py \\
    --input checkpoints/run/vit_small_imagenet-1k_ssl_model_weight_ema.pkl \\
    --output checkpoints/hf_release/sinter_ssl_vits16_in1k_ep200_ema.safetensors

  # Inspect embedded metadata & tensor statistics in an exported .safetensors file:
  uv run python scripts/export_safetensors.py \\
    --inspect checkpoints/hf_release/sinter_ssl_vits16_in1k_ep200_ema.safetensors

  # Upload an export folder (weights + Model Card README.md) to a PRIVATE Hugging Face repo:
  uv run python scripts/export_safetensors.py \\
    --push_dir checkpoints/hf_release --repo_id 4rtemi5/sinter-ssl
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
import argparse
import json
import os
import sys
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from src.base_config import Config  # noqa: E402
from src.checkpointing import (  # noqa: E402
    _normalize_nested_dicts,
    load_checkpoint,
    load_checkpoint_metadata,
    save_safetensors,
)

_CANONICAL_META_KEYS = frozenset(
    {f.name for f in dataclass_fields(Config)}
    | {
        "schema_version",
        "epoch",
        "is_ema",
        "is_soup",
        "is_milestone",
        "is_latest",
        "has_opt_state",
        "has_train_state",
        "soup_epochs",
        "soup_weights",
        "soup_project_manifold",
        "soup_kernel_standardization",
        "soup_ws_self_attention",
        "soup_pin_encoder_norm",
        "val_1nn_acc",
        "val_centroid_acc",
        "ema_1nn_acc",
        "ema_centroid_acc",
    }
)


def _prune_legacy_meta(meta: dict[str, Any] | None) -> dict[str, Any] | None:
    if not meta:
        return meta
    return {k: v for k, v in meta.items() if k in _CANONICAL_META_KEYS}


def _compare_trees(ref: Any, loaded: Any, prefix: str = "") -> tuple[int, float]:
    """Return ``(leaf_count, max_abs_diff)`` and assert identical structure/shapes/dtypes."""
    if isinstance(ref, dict):
        if not isinstance(loaded, dict) or set(ref.keys()) != set(loaded.keys()):
            raise AssertionError(
                f"Dict key mismatch at {prefix!r}: {sorted(ref.keys())} vs "
                f"{sorted(loaded.keys()) if isinstance(loaded, dict) else type(loaded)}"
            )
        total_leaves = 0
        max_diff = 0.0
        for k in ref:
            c, d = _compare_trees(ref[k], loaded[k], f"{prefix}/{k}" if prefix else str(k))
            total_leaves += c
            max_diff = max(max_diff, d)
        return total_leaves, max_diff

    a = np.asarray(ref)
    b = np.asarray(loaded)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(
            f"Leaf mismatch at {prefix!r}: ref=({a.shape}, {a.dtype}) vs loaded=({b.shape}, {b.dtype})"
        )
    diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if a.size else 0.0
    if not np.array_equal(a, b):
        raise AssertionError(f"Non-exact leaf values at {prefix!r}: max_abs_diff={diff:.3e}")
    return 1, diff


def export_one(
    input_path: str,
    output_path: str,
    *,
    verify: bool = True,
    prune_legacy_meta: bool = True,
) -> dict[str, Any]:
    """Convert ``input_path`` to ``output_path`` (.safetensors) and optionally verify bit-exact parity."""
    if not output_path.lower().endswith(".safetensors"):
        raise ValueError(f"--output must end with '.safetensors', got {output_path!r}.")

    variables, meta = load_checkpoint(input_path, weights_only=True)
    params = _normalize_nested_dicts(variables["params"])
    batch_stats = _normalize_nested_dicts(variables.get("batch_stats", {}) or {})
    if prune_legacy_meta:
        meta = _prune_legacy_meta(meta)

    save_safetensors(output_path, params, batch_stats, extra_meta=meta)
    size_mb = os.path.getsize(output_path) / (1024.0 * 1024.0)
    print(f"Exported {input_path} -> {output_path} ({size_mb:.2f} MiB)")

    if verify:
        reloaded, reloaded_meta = load_checkpoint(output_path, weights_only=True)
        p_leaves, p_diff = _compare_trees(params, reloaded["params"], "params")
        b_leaves, b_diff = _compare_trees(batch_stats, reloaded["batch_stats"], "batch_stats")
        print(
            f"Verified bit-exact round-trip: {p_leaves} param leaves (max_diff={p_diff:.3e}), "
            f"{b_leaves} batch_stats leaves (max_diff={b_diff:.3e}), "
            f"embedded_meta_keys={len(reloaded_meta or {})}"
        )
        return reloaded_meta or {}

    return load_checkpoint_metadata(output_path) or {}


def inspect_safetensors(path: str) -> None:
    from safetensors import safe_open

    size_mb = os.path.getsize(path) / (1024.0 * 1024.0)
    dtypes: set[str] = set()
    n_params = 0
    n_bstats = 0
    total_elems = 0
    with safe_open(path, framework="numpy") as f:
        keys = list(f.keys())
        for k in keys:
            sl = f.get_slice(k)
            shape = sl.get_shape()
            dtypes.add(str(sl.get_dtype()))
            elems = int(np.prod(shape)) if shape else 1
            total_elems += elems
            if k.startswith("params/"):
                n_params += 1
            elif k.startswith("batch_stats/"):
                n_bstats += 1
    meta = load_checkpoint_metadata(path) or {}
    print(
        f"File: {path} ({size_mb:.2f} MiB)\n"
        f"Tensors: {len(keys)} total ({n_params} params, {n_bstats} batch_stats), "
        f"{total_elems:,} elements, dtypes={sorted(dtypes)}\n"
        f"Embedded metadata ({len(meta)} keys):"
    )
    print(json.dumps(meta, indent=2, sort_keys=True))


def push_folder_to_hub(
    folder_path: str,
    repo_id: str,
    *,
    private: bool = True,
    commit_message: str = "Upload Sinter-SSL safetensors weights",
) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on Hugging Face Hub as: {who.get('name')}")

    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    info = api.repo_info(repo_id=repo_id, repo_type="model")
    if private and not info.private:
        raise RuntimeError(
            f"Safety abort: target repo {repo_id!r} is PUBLIC, but private=True was requested!"
        )
    print(f"Target HF model repo verified: {repo_id} (private={info.private})")

    url = api.upload_folder(
        folder_path=folder_path,
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=["*.pkl", "*.tmp", ".DS_Store", "__pycache__/*"],
    )
    print(f"Upload complete: {url}")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Export Sinter-SSL checkpoints to self-contained .safetensors and optionally push to HF Hub."
    )
    ap.add_argument("--input", type=str, default=None, help="Input .pkl checkpoint path.")
    ap.add_argument("--output", type=str, default=None, help="Output .safetensors path.")
    ap.add_argument(
        "--no_verify",
        action="store_true",
        help="Skip bit-exact reload verification after export.",
    )
    ap.add_argument(
        "--keep_all_meta",
        action="store_true",
        help="Keep non-canonical/legacy keys from source .meta.json instead of pruning to Config fields.",
    )
    ap.add_argument(
        "--inspect",
        type=str,
        default=None,
        help="Inspect tensor summary and embedded metadata of a .safetensors file.",
    )
    ap.add_argument(
        "--push_dir",
        type=str,
        default=None,
        help="Upload all safetensors/README files in this directory to Hugging Face Hub.",
    )
    ap.add_argument(
        "--repo_id",
        type=str,
        default=None,
        help="Hugging Face model repo ID (e.g. '4rtemi5/sinter-ssl').",
    )
    ap.add_argument(
        "--public",
        action="store_true",
        help="Allow public HF repo creation/upload (default is strictly PRIVATE).",
    )
    ap.add_argument(
        "--commit_message",
        type=str,
        default="Upload Sinter-SSL ImageNet-1k ViT-S/16 safetensors weights",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    did_work = False

    if args.input or args.output:
        if not (args.input and args.output):
            raise SystemExit("Both --input and --output are required for export.")
        export_one(
            args.input,
            args.output,
            verify=not args.no_verify,
            prune_legacy_meta=not args.keep_all_meta,
        )
        did_work = True

    if args.inspect:
        inspect_safetensors(args.inspect)
        did_work = True

    if args.push_dir:
        if not args.repo_id:
            raise SystemExit("--repo_id is required when using --push_dir.")
        push_folder_to_hub(
            args.push_dir,
            args.repo_id,
            private=not args.public,
            commit_message=args.commit_message,
        )
        did_work = True

    if not did_work:
        raise SystemExit("Nothing to do. Pass --input/--output, --inspect, or --push_dir/--repo_id.")


if __name__ == "__main__":
    main()
