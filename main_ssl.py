# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""CLI entrypoint for Sinter-SSL pretraining and Learning Rate Finder."""

from __future__ import annotations

import argparse
import glob
import importlib
import multiprocessing
import os
import subprocess
import sys

import simple_parsing

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

if multiprocessing.current_process().name != "MainProcess":
    # Prevent spawned child processes (e.g. dataset workers) from allocating GPU VRAM.
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

try:
    multiprocessing.set_start_method("spawn", force=True)
except Exception:
    pass


def main(argv: list[str] | None = None) -> None:
    raw_argv = list(sys.argv[1:] if argv is None else argv)

    if ("-h" in raw_argv or "--help" in raw_argv) and "--config" not in raw_argv:
        print(
            "usage: sinter-train --config CONFIG_NAME [--lrf] [--override_kwargs...]\n"
            "\nAvailable presets in configs/: in1k, cifar10, cifar100, cub200\n"
            "Or pass a path to a custom .py config:\n"
            "  uv run sinter-train --config configs/in1k.py\n"
            "\nExamples:\n"
            "  uv run sinter-train --config in1k --help\n"
            "  uv run sinter-train --config cifar100 --arch vit_tiny --mlp_head_hidden_dim 1024\n"
            "  uv run sinter-train --config in1k --lrf --lrf_steps 200"
        )
        return

    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument(
        "--config",
        type=str,
        default="in1k",
        help="Preset name in configs/ (in1k, cifar10, cifar100, cub200) or path to a .py config.",
    )
    base_parser.add_argument(
        "--lrf",
        action="store_true",
        help="Run the exponential Learning Rate Finder and exit.",
    )
    base_args, remaining_args = base_parser.parse_known_args(raw_argv)

    config_name = base_args.config
    if config_name == "all":
        configs = sorted(
            os.path.basename(f)[:-3]
            for f in glob.glob("configs/*.py")
            if not f.endswith("__init__.py")
        )
        print(f"Found {len(configs)} configurations: {', '.join(configs)}")
        for cfg in configs:
            print(f"\n{'=' * 60}\nRunning Sinter-SSL with config: {cfg}\n{'=' * 60}\n")
            cmd = [sys.executable, "-m", "main_ssl", "--config", cfg, *remaining_args]
            subprocess.run(cmd, check=True)
        return

    if config_name.endswith(".py"):
        config_name = config_name[:-3]
    module_name = config_name.replace("/", ".") if "/" in config_name else f"configs.{config_name}"

    try:
        config_module = importlib.import_module(module_name)
        base_config = config_module.get_config()
    except ImportError as exc:
        print(f"Error: Could not load config module {module_name!r}.\n{exc}", file=sys.stderr)
        sys.exit(1)

    from src.base_config import Config

    parser = simple_parsing.ArgumentParser(
        description="Sinter-SSL Self-Supervised Vision Transformer Training"
    )
    parser.add_argument(
        "--config",
        type=str,
        dest="config_name_arg",
        required=True,
        help="Preset name in configs/ or path to a .py config.",
    )
    parser.add_argument(
        "--lrf",
        action="store_true",
        help="Run the exponential Learning Rate Finder and exit.",
    )
    parser.add_argument(
        "--lrf_min_lr",
        type=float,
        default=1e-4,
        help="LRF sweep start learning rate (default: 1e-4).",
    )
    parser.add_argument(
        "--lrf_max_lr",
        type=float,
        default=1e-2,
        help="LRF sweep end learning rate (default: 1e-2).",
    )
    parser.add_argument(
        "--lrf_steps",
        type=int,
        default=200,
        help="Number of LRF sweep steps (default: 200).",
    )
    parser.add_arguments(Config, dest="config", default=base_config)
    args = parser.parse_args(raw_argv)
    config = args.config

    if args.lrf:
        from src.lrf import run_lrf

        run_lrf(
            config,
            min_lr=args.lrf_min_lr,
            max_lr=args.lrf_max_lr,
            num_steps=args.lrf_steps,
        )
        return

    from src.trainer import train

    train(config)


if __name__ == "__main__":
    main()
