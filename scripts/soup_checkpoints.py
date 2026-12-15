#!/usr/bin/env python
# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Create a float64 manifold-projected Sinter-SSL milestone/EMA weight soup.

Averages checkpoints in float64, combines BatchNorm statistics via the exact mixture
law of total variance, and re-applies ``standardize_kernels`` + ``pin_encoder_norm_affine``
on CPU to eliminate chord shrinkage on the weight-standardized / pinned-LN manifold.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.checkpointing import soup_checkpoints  # noqa: E402


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ("true", "1", "yes", "y", "on"):
        return True
    if s in ("false", "0", "no", "n", "off"):
        return False
    raise argparse.ArgumentTypeError(f"Boolean expected, got {v!r}")


def parse_args():
    p = argparse.ArgumentParser(
        description="Float64 manifold-projected checkpoint soup for Sinter-SSL."
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Input checkpoint (.pkl, .safetensors, or hf://) paths to average.",
    )
    p.add_argument(
        "--output",
        type=str,
        required=True,
        help="Output path (.safetensors for self-contained weights, or .pkl + .meta.json).",
    )
    p.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=None,
        help="Optional non-negative soup weights matching --inputs (defaults to uniform).",
    )
    p.add_argument(
        "--project_manifold",
        type=_str2bool,
        default=True,
        help="Re-apply standardize_kernels and pin_encoder_norm_affine after averaging.",
    )
    p.add_argument("--kernel_standardization", type=_str2bool, default=None)
    p.add_argument("--ws_self_attention", type=_str2bool, default=None)
    p.add_argument("--pin_encoder_norm", type=_str2bool, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    weights = args.weights if args.weights else None
    _, meta = soup_checkpoints(
        args.inputs,
        args.output,
        weights=weights,
        project_manifold=args.project_manifold,
        kernel_standardization=args.kernel_standardization,
        ws_self_attention=args.ws_self_attention,
        pin_encoder_norm=args.pin_encoder_norm,
    )
    print(
        f"Saved manifold-projected soup ({len(args.inputs)} checkpoints, "
        f"epochs={meta.get('soup_epochs')}, ks={meta.get('soup_kernel_standardization')}, "
        f"pin_ln={meta.get('soup_pin_encoder_norm')}) -> {args.output}"
    )


if __name__ == "__main__":
    main()
