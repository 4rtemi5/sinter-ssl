# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Sinter-SSL loss primitives: spatial sintering, directional [CLS] LOO, and tangent RoI."""

from src.centroid_posterior import planetary_centroid
from src.loss.calibration import _teacher_probs_from_dist, resolve_calibration_stats
from src.loss.certainty import (
    _pairwise_dist_matrix,
    _view_certainty_stats,
    get_sq_dist,
    log1mexp,
    log_bce,
)
from src.loss.cls_ssl import ClsSslLossOptions, compute_cls_ssl_loss
from src.loss.distill_scan import (
    _chunked_centroid_distillation,
    _full_distillation,
)
from src.loss.roi_align import (
    compute_roi_patch_align_loss,
    sample_stopgrad_global_roi_targets,
)
from src.loss.soft_ssl import (
    SoftSslLossOptions,
    _compute_auto_pos_scale,
    compute_soft_ssl_loss,
)

__all__ = [
    "SoftSslLossOptions",
    "compute_soft_ssl_loss",
    "ClsSslLossOptions",
    "compute_cls_ssl_loss",
    "sample_stopgrad_global_roi_targets",
    "compute_roi_patch_align_loss",
    "_compute_auto_pos_scale",
    "planetary_centroid",
    "get_sq_dist",
    "log1mexp",
    "log_bce",
    "_pairwise_dist_matrix",
    "_view_certainty_stats",
    "_teacher_probs_from_dist",
    "resolve_calibration_stats",
    "_chunked_centroid_distillation",
    "_full_distillation",
]
