# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Standalone Sinter-SSL checkpoint evaluation CLI (k-NN, NCM, online centroid probe)."""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

from src.base_config import Config
from src.checkpointing import (
    apply_checkpoint_metadata_to_config,
    load_checkpoint_metadata,
)
from src.tracking import checkpoint_run_tag, finish_tracker, init_tracker


def _str2bool(v: str) -> bool:
    return v.lower() in ("true", "1", "yes")


def _explicit_cli_flags(argv: list[str]) -> set[str]:
    explicit: set[str] = set()
    for tok in argv:
        if tok.startswith("--"):
            explicit.add(tok[2:].split("=", 1)[0])
    return explicit


def build_eval_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Evaluate a Sinter-SSL checkpoint (k-NN, NCM, online probe) with local Trackio logging."
    )
    ap.add_argument(
        "weights",
        nargs="?",
        default=None,
        help="Path to checkpoint (.safetensors, .pkl, or hf://repo/file.safetensors).",
    )
    ap.add_argument("--weights", dest="weights_flag", type=str, default=None)
    ap.add_argument(
        "--config_name",
        type=str,
        default="in1k",
        help="Dataset preset: in1k (or in1k_vits), cifar10, cifar100, cub200, cub200_bbox.",
    )
    ap.add_argument("--arch", type=str, default=None)
    ap.add_argument("--dataset", type=str, default=None)
    ap.add_argument("--num_classes", type=int, default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--base_size", type=int, default=None)
    ap.add_argument("--use_bbox_crop", type=_str2bool, default=None)
    ap.add_argument("--vit_patch_size", type=int, default=None)
    ap.add_argument("--emb_dims", type=int, default=512)
    ap.add_argument("--mlp_head_hidden_dim", type=int, default=None)
    ap.add_argument("--n_last_blocks", type=int, default=1)
    ap.add_argument("--pooling", type=str, default="certainty")
    ap.add_argument("--pos_embed_interpolate", type=_str2bool, default=None)
    ap.add_argument("--compute_dtype", type=str, default=None)
    ap.add_argument("--use_cls_token", type=_str2bool, default=None)
    ap.add_argument("--cls_mask_patch_queries", type=_str2bool, default=None)
    ap.add_argument("--attn_softmax_mode", type=str, default="barron")
    ap.add_argument("--eval_against", type=str, default="both")
    ap.add_argument("--eval_batch_size", type=int, default=512)
    ap.add_argument("--knn_chunk_size", type=int, default=100)
    ap.add_argument(
        "--knn_standardize",
        nargs="?",
        const=True,
        default=False,
        type=_str2bool,
    )
    ap.add_argument("--knn_whitening", type=str, default=None)
    ap.add_argument("--knn_zca_reg", type=float, default=None)
    ap.add_argument("--knn_zca_power", type=float, default=None)
    ap.add_argument("--knn_metric", type=str, default=None)
    ap.add_argument("--knn_weighting", type=str, default=None)
    ap.add_argument("--knn_temperature", type=float, default=None)
    ap.add_argument("--eval_ks", type=str, default=None)
    ap.add_argument(
        "--eval_ncm",
        nargs="?",
        const=True,
        default=None,
        type=_str2bool,
    )
    ap.add_argument("--max_batches", type=int, default=0)
    ap.add_argument("--center_crop", type=_str2bool, default=True)
    ap.add_argument("--use_trackio", type=_str2bool, default=True)
    ap.add_argument("--trackio_project", type=str, default="sinter-ssl-eval")
    ap.add_argument("--run_name", type=str, default=None)
    ap.add_argument("--output_json", type=str, default=None)
    return ap


def resolve_eval_config(argv: list[str] | None = None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_eval_argparser()
    cli, _ = ap.parse_known_args(raw_argv)
    if cli.weights is None and cli.weights_flag is not None:
        cli.weights = cli.weights_flag
    known_flags = {
        tok[2:]
        for act in ap._actions
        for tok in act.option_strings
        if tok.startswith("--")
    }
    explicit = _explicit_cli_flags(raw_argv) & known_flags

    config_name = cli.config_name
    if config_name in ("in1k", "in1k_vits"):
        config = Config(
            dataset=cli.dataset or "ILSVRC/imagenet-1k",
            num_classes=cli.num_classes or 1000,
            img_size=cli.img_size or 224,
            base_size=cli.base_size or 256,
            emb_dims=cli.emb_dims,
            compute_dtype="bfloat16",
            arch=cli.arch or "vit_small",
            vit_patch_size=cli.vit_patch_size or 16,
            pooling=cli.pooling,
            attn_softmax_mode=cli.attn_softmax_mode,
            model_weights=cli.weights
            or "./checkpoints/in1k-vits-200ep/vit_small_imagenet-1k_ssl_model_weight_ema.pkl",
            epochs=200,
            knn_chunk_size=cli.knn_chunk_size,
            eval_batch_size=cli.eval_batch_size,
            eval_against=cli.eval_against,
        )
    elif config_name in ("cifar10", "cifar10_vit"):
        config = Config(
            dataset="uoft-cs/cifar10",
            num_classes=10,
            img_size=32,
            base_size=32,
            emb_dims=cli.emb_dims,
            compute_dtype="bfloat16",
            arch=cli.arch or "vit_small",
            vit_patch_size=cli.vit_patch_size or 4,
            pooling=cli.pooling,
            attn_softmax_mode=cli.attn_softmax_mode,
            model_weights=cli.weights,
            epochs=200,
            knn_chunk_size=cli.knn_chunk_size,
            eval_batch_size=cli.eval_batch_size,
            eval_against=cli.eval_against,
        )
    elif config_name in ("cifar100", "cifar100_vit"):
        config = Config(
            dataset="uoft-cs/cifar100",
            num_classes=100,
            img_size=32,
            base_size=32,
            emb_dims=cli.emb_dims,
            compute_dtype="bfloat16",
            arch=cli.arch or "vit_small",
            vit_patch_size=cli.vit_patch_size or 4,
            pooling=cli.pooling,
            attn_softmax_mode=cli.attn_softmax_mode,
            model_weights=cli.weights,
            epochs=200,
            knn_chunk_size=cli.knn_chunk_size,
            eval_batch_size=cli.eval_batch_size,
            eval_against=cli.eval_against,
        )
    elif config_name in ("cub200", "cub200_bbox"):
        is_bbox = config_name == "cub200_bbox"
        config = Config(
            dataset="bentrevett/caltech-ucsd-birds-200-2011",
            num_classes=200,
            img_size=224,
            base_size=299 if is_bbox else 256,
            use_bbox_crop=is_bbox,
            emb_dims=cli.emb_dims,
            compute_dtype="bfloat16",
            arch=cli.arch or "vit_small",
            vit_patch_size=cli.vit_patch_size or 16,
            pooling=cli.pooling,
            attn_softmax_mode=cli.attn_softmax_mode,
            model_weights=cli.weights,
            epochs=200,
            knn_chunk_size=cli.knn_chunk_size,
            eval_batch_size=cli.eval_batch_size,
            eval_against=cli.eval_against,
        )
    else:
        raise NotImplementedError(
            f"Unknown config_name={config_name!r}; expected in1k, cifar10, cifar100, cub200, or cub200_bbox."
        )

    for attr in (
        "arch",
        "dataset",
        "num_classes",
        "img_size",
        "base_size",
        "use_bbox_crop",
        "vit_patch_size",
        "mlp_head_hidden_dim",
        "n_last_blocks",
        "pos_embed_interpolate",
        "compute_dtype",
        "use_cls_token",
        "cls_mask_patch_queries",
        "knn_standardize",
        "knn_whitening",
        "knn_zca_reg",
        "knn_zca_power",
        "knn_metric",
        "knn_weighting",
        "knn_temperature",
        "eval_ncm",
    ):
        val = getattr(cli, attr)
        if val is not None:
            setattr(config, attr, val)
    if "pooling" in explicit and cli.pooling is not None:
        config.pooling = cli.pooling
    if cli.eval_ks:
        config.eval_ks = tuple(
            int(tok.strip()) for tok in cli.eval_ks.split(",") if tok.strip()
        )

    config.use_trackio = cli.use_trackio
    config.trackio_project = cli.trackio_project

    effective_explicit = set(explicit)
    if config.model_weights:
        meta = load_checkpoint_metadata(config.model_weights)
        if (
            meta is not None
            and "config_name" in explicit
            and meta.get("dataset") is not None
            and config.dataset is not None
            and meta.get("dataset") != config.dataset
        ):
            effective_explicit |= {
                "dataset",
                "num_classes",
                "img_size",
                "base_size",
                "use_bbox_crop",
            }
        apply_checkpoint_metadata_to_config(
            config, meta, explicit_overrides=effective_explicit
        )

    return config, cli, effective_explicit


def main(argv: list[str] | None = None) -> None:
    config, cli, effective_explicit = resolve_eval_config(argv)
    config_name = cli.config_name
    default_name = f"{config_name}-{checkpoint_run_tag(config.model_weights)}"
    from src.eval import eval_model_ssl

    init_tracker(
        config,
        project=cli.trackio_project,
        name=cli.run_name or None,
        default_name=default_name,
    )
    try:
        metrics = eval_model_ssl(
            config,
            eval_name=config_name,
            center_crop_train=cli.center_crop,
            explicit_overrides=effective_explicit,
            max_batches=cli.max_batches,
        )
        if cli.output_json:
            os.makedirs(
                os.path.dirname(os.path.abspath(cli.output_json)), exist_ok=True
            )
            tmp_json = f"{cli.output_json}.tmp.{os.getpid()}"
            with open(tmp_json, "w", encoding="utf-8") as jf:
                json.dump(metrics, jf, indent=2, sort_keys=True)
            os.replace(tmp_json, cli.output_json)
    finally:
        finish_tracker()
    print("Done.")


if __name__ == "__main__":
    main()
