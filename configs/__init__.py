# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Preset configurations reproducing all Sinter-SSL paper experiments."""

from configs.cifar10 import get_config as get_cifar10_config
from configs.cifar100 import get_config as get_cifar100_config
from configs.cub200 import get_config as get_cub200_config
from configs.in1k import get_config as get_in1k_config

__all__ = [
    "get_in1k_config",
    "get_cifar10_config",
    "get_cifar100_config",
    "get_cub200_config",
]
