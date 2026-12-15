# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Zero-shot dense foreground localization benchmark on CUB-200-2011.

Evaluates emergent zero-parameter token certainty maps from Sinter-SSL Vision
Transformers against ground-truth bird bounding boxes on ``bentrevett/caltech-ucsd-birds-200-2011``
(test split, N=5,794):
  - ``enc_cmag``: Encoder token magnitude gate ``c_mag = z / (1 + z)``
  - ``prenorm_cmag``: Pre-LayerNorm residual-stream token magnitude gate
  - ``enc_certainty``: Full loss-native certainty ``c_mag * SNR`` on encoder tokens
  - ``enc_deviation``: Per-token squared deviation ``||x_t - x_bar||^2 / d``
  - ``head_cmag`` / ``head_certainty`` / ``head_deviation``: Per-token projection-head maps
  - ``cls_attn``: Final-block head-averaged ``[CLS] -> patch`` attention map
  - ``lost`` / ``euc_lost`` / ``tokencut`` / ``euc_tokencut``: Graph & spectral foreground discovery

Reports threshold-free Pixel AUROC, fixed threshold (tau=0.50), per-image Otsu,
optional train-split-selected thresholds (zero test-set peek), and global sweep
Mask mIoU / Box mIoU / CorLoc@0.5.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.50")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from datasets import load_dataset as hf_load_dataset  # noqa: E402
from PIL import Image  # noqa: E402
from scipy import linalg as sp_linalg, ndimage  # noqa: E402

from src.augmentations import normalize  # noqa: E402
from src.barron_softmax import barron_softmax  # noqa: E402
from src.checkpointing import MODEL_CLASSES, load_checkpoint  # noqa: E402
from src.tracking import finish_tracker, init_tracker, log_metrics  # noqa: E402

THRESHOLDS = (0.25, 0.35, 0.45, 0.50, 0.55, 0.65)


def infer_ckpt_dims(params: dict) -> tuple[int, int]:
    """Infer ``(emb_dims, num_classes)`` directly from checkpoint parameter tree."""
    emb_dims = 512
    for key in ("mlp_head_out", "head"):
        if key in params and "kernel" in params[key]:
            emb_dims = int(params[key]["kernel"].shape[-1])
            break
    num_classes = 1000
    if "head_linear" in params and "kernel" in params["head_linear"]:
        num_classes = int(params["head_linear"]["kernel"].shape[-1])
    elif "centroids" in params:
        num_classes = int(params["centroids"].shape[0])
    return emb_dims, num_classes


def _extract_last_block_keys(
    params: dict, prev_tokens: jax.Array, fallback_tokens: jax.Array
) -> jax.Array:
    """Extract final-block SelfAttention Key descriptors ``(B, L, D)`` (with QK-LayerNorm)."""
    tr_params = params.get("Transformer", {})
    if not isinstance(tr_params, dict):
        return fallback_tokens
    block_indices = [
        int(k.split("_", 1)[1])
        for k in tr_params.keys()
        if k.startswith("encoderblock_") and k.split("_", 1)[1].isdigit()
    ]
    if not block_indices:
        return fallback_tokens
    eb = tr_params.get(f"encoderblock_{max(block_indices)}", {})
    ln0 = eb.get("LayerNorm_0")
    sa0 = eb.get("SelfAttention_0")
    if not (isinstance(ln0, dict) and isinstance(sa0, dict) and "key" in sa0):
        return fallback_tokens

    x_f32 = prev_tokens.astype(jnp.float32)
    mu = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x_f32 - mu), axis=-1, keepdims=True)
    h = (x_f32 - mu) * jax.lax.rsqrt(var + 1e-6)
    if "scale" in ln0:
        h = h * ln0["scale"].astype(jnp.float32)
    if "bias" in ln0:
        h = h + ln0["bias"].astype(jnp.float32)

    k_param = sa0["key"]
    k_kern = k_param["kernel"].astype(jnp.float32)
    k_heads = jnp.einsum("bld,dhk->blhk", h, k_kern)
    if "bias" in k_param:
        k_heads = k_heads + k_param["bias"].astype(jnp.float32)
    if "key_ln" in sa0 and isinstance(sa0["key_ln"], dict):
        k_mu = jnp.mean(k_heads, axis=-1, keepdims=True)
        k_var = jnp.mean(jnp.square(k_heads - k_mu), axis=-1, keepdims=True)
        k_heads = (k_heads - k_mu) * jax.lax.rsqrt(k_var + 1e-6)
        if "scale" in sa0["key_ln"]:
            k_heads = k_heads * sa0["key_ln"]["scale"].astype(jnp.float32)
        if "bias" in sa0["key_ln"]:
            k_heads = k_heads + sa0["key_ln"]["bias"].astype(jnp.float32)
    return k_heads.reshape(x_f32.shape[0], x_f32.shape[1], -1)


def _extract_last_block_cls_attn(
    params: dict, prev_tokens: jax.Array, softmax_mode: str = "barron"
) -> jax.Array | None:
    """Extract final-block head-averaged ``[CLS] -> patch`` attention map ``(B, T_patch)``."""
    tr_params = params.get("Transformer", {})
    if not isinstance(tr_params, dict):
        return None
    block_indices = [
        int(k.split("_", 1)[1])
        for k in tr_params.keys()
        if k.startswith("encoderblock_") and k.split("_", 1)[1].isdigit()
    ]
    if not block_indices:
        return None
    eb = tr_params.get(f"encoderblock_{max(block_indices)}", {})
    ln0 = eb.get("LayerNorm_0")
    sa0 = eb.get("SelfAttention_0")
    if not (
        isinstance(ln0, dict)
        and isinstance(sa0, dict)
        and "query" in sa0
        and "key" in sa0
    ):
        return None

    x_f32 = prev_tokens.astype(jnp.float32)
    mu = jnp.mean(x_f32, axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(x_f32 - mu), axis=-1, keepdims=True)
    h = (x_f32 - mu) * jax.lax.rsqrt(var + 1e-6)
    if "scale" in ln0:
        h = h * ln0["scale"].astype(jnp.float32)
    if "bias" in ln0:
        h = h + ln0["bias"].astype(jnp.float32)

    def _proj_and_qk_ln(proj_dict, ln_key):
        out = jnp.einsum("bld,dhk->blhk", h, proj_dict["kernel"].astype(jnp.float32))
        if "bias" in proj_dict:
            out = out + proj_dict["bias"].astype(jnp.float32)
        if ln_key in sa0 and isinstance(sa0[ln_key], dict):
            m = jnp.mean(out, axis=-1, keepdims=True)
            v = jnp.mean(jnp.square(out - m), axis=-1, keepdims=True)
            out = (out - m) * jax.lax.rsqrt(v + 1e-6)
            if "scale" in sa0[ln_key]:
                out = out * sa0[ln_key]["scale"].astype(jnp.float32)
            if "bias" in sa0[ln_key]:
                out = out + sa0[ln_key]["bias"].astype(jnp.float32)
        return out

    q_heads = _proj_and_qk_ln(sa0["query"], "query_ln")
    k_heads = _proj_and_qk_ln(sa0["key"], "key_ln")
    q_cls = q_heads[:, 0, :, :]
    scale = 1.0 / jnp.sqrt(float(q_cls.shape[-1]))
    logits = jnp.einsum("bhd,blhd->bhl", q_cls, k_heads) * scale
    attn = (
        barron_softmax(logits, axis=-1)
        if softmax_mode == "barron"
        else jax.nn.softmax(logits, axis=-1)
    )
    return jnp.mean(attn[:, :, 1:], axis=1)


def build_eval_fn(
    model,
    params,
    batch_stats,
    return_keys: bool = False,
    return_cls_attn: bool = False,
):
    """Build JIT-compiled dense token extractor (``encode_tokens`` + ``head_forward``)."""
    variables = {"params": params, "batch_stats": batch_stats}
    num_layers = int(getattr(model, "num_layers", 1) or 1)
    has_cls = bool(getattr(model, "use_cls_token", True))
    softmax_mode = str(getattr(model, "attn_softmax_mode", "barron") or "barron")

    @jax.jit
    def _extract(x_u8: jax.Array):
        x = normalize(x_u8.astype(jnp.float32) / 255.0)
        cls_attn = None
        if (return_keys or (return_cls_attn and has_cls)) and num_layers >= 2:
            normed_list, pre_list = model.apply(
                variables,
                x,
                train=False,
                return_last_n=2,
                return_prenorm=True,
                method="encode_tokens",
            )
            tokens = normed_list[-1]
            x_prenorm = pre_list[-1]
            prev_pre = pre_list[-2] if pre_list[-2] is not None else tokens
            key_tokens = _extract_last_block_keys(
                params, prev_pre, tokens if x_prenorm is None else x_prenorm
            )
            if return_cls_attn and has_cls:
                cls_attn = _extract_last_block_cls_attn(
                    params, prev_pre, softmax_mode=softmax_mode
                )
        else:
            tokens, x_prenorm = model.apply(
                variables, x, train=False, return_prenorm=True, method="encode_tokens"
            )
            key_tokens = tokens if x_prenorm is None else x_prenorm

        patch_tokens = tokens[:, 1:, :] if has_cls else tokens
        patch_prenorm = (
            (x_prenorm[:, 1:, :] if has_cls else x_prenorm)
            if x_prenorm is not None
            else patch_tokens
        )
        patch_keys = key_tokens[:, 1:, :] if has_cls else key_tokens

        _rep, _rep_lin, head_tokens, _centroids = model.apply(
            variables,
            tokens,
            x_prenorm,
            train=False,
            pooling="certainty",
            method="head_forward",
        )
        if return_cls_attn and has_cls:
            eff_cls_attn = (
                cls_attn
                if cls_attn is not None
                else jnp.zeros((patch_tokens.shape[0], patch_tokens.shape[1]), dtype=jnp.float32)
            )
            return (
                patch_tokens.astype(jnp.float32),
                patch_prenorm.astype(jnp.float32),
                head_tokens.astype(jnp.float32),
                patch_keys.astype(jnp.float32),
                eff_cls_attn.astype(jnp.float32),
            )
        if return_keys:
            return (
                patch_tokens.astype(jnp.float32),
                patch_prenorm.astype(jnp.float32),
                head_tokens.astype(jnp.float32),
                patch_keys.astype(jnp.float32),
            )
        return (
            patch_tokens.astype(jnp.float32),
            patch_prenorm.astype(jnp.float32),
            head_tokens.astype(jnp.float32),
        )

    return _extract


def _token_stats_maps(seq: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
    z = np.mean(np.square(seq), axis=-1)
    cmag = z / (1.0 + z)
    mean = np.mean(seq, axis=1, keepdims=True)
    sig = np.mean(np.square(mean), axis=-1)
    noise = np.mean(np.square(seq - mean), axis=-1)
    snr = sig / (sig + noise + 1e-8)
    return {
        f"{prefix}_cmag": cmag,
        f"{prefix}_certainty": cmag * snr,
        f"{prefix}_deviation": noise,
    }


def _map_signed_zero_to_half(scores: np.ndarray) -> np.ndarray:
    """Monotonically map signed scores to ``[0, 1]`` with ``0.0 -> 0.5``."""
    out = np.empty_like(scores, dtype=np.float32)
    for b in range(scores.shape[0]):
        s = scores[b].astype(np.float64)
        pos_max = float(np.max(np.maximum(s, 0.0)))
        neg_min = float(np.min(np.minimum(s, 0.0)))
        if pos_max <= 1e-12 and neg_min >= -1e-12:
            out[b] = 0.0
            continue
        pos_part = np.where(s >= 0.0, 0.5 + 0.5 * (s / max(pos_max, 1e-12)), 0.0)
        neg_part = np.where(s < 0.0, 0.5 * (1.0 - (s / min(neg_min, -1e-12))), 0.0)
        out[b] = np.clip(pos_part + neg_part, 0.0, 1.0).astype(np.float32)
    return out


def compute_lost_and_tokencut_maps(
    key_seq: np.ndarray,
    enc_cmag: np.ndarray,
    *,
    ncut_tau: float = 0.2,
) -> dict[str, np.ndarray]:
    """Compute LOST, Euclidean-seeded LOST, TokenCut, and Euclidean-oriented TokenCut maps."""
    bsz, n_tok, _ = key_seq.shape
    norms = np.maximum(np.linalg.norm(key_seq.astype(np.float64), axis=-1, keepdims=True), 1e-8)
    k_hat = key_seq.astype(np.float64) / norms
    sims = np.einsum("bid,bjd->bij", k_hat, k_hat)

    k_cand = min(100, max(1, n_tok // 2))
    grid_side = int(round(np.sqrt(n_tok)))
    corners = (
        [0, grid_side - 1, n_tok - grid_side, n_tok - 1]
        if grid_side * grid_side == n_tok and grid_side >= 2
        else [0, n_tok - 1]
    )

    lost_raw = np.zeros((bsz, n_tok), dtype=np.float32)
    euc_lost_raw = np.zeros((bsz, n_tok), dtype=np.float32)
    tcut_raw = np.zeros((bsz, n_tok), dtype=np.float32)
    euc_tcut_raw = np.zeros((bsz, n_tok), dtype=np.float32)

    for b in range(bsz):
        A = sims[b]
        cm = np.asarray(enc_cmag[b], dtype=np.float64)
        cm01 = (cm - cm.min()) / max(float(cm.max() - cm.min()), 1e-12)

        pos_adj = (A > 0.0).astype(np.float64)
        degrees = np.sum(pos_adj, axis=-1)
        order = np.argsort(degrees, kind="mergesort")
        p_star = int(order[0])
        cand = order[:k_cand]
        m_set = cand[A[p_star, cand] > 0.0]
        if m_set.size == 0:
            m_set = np.asarray([p_star], dtype=np.int64)
        lost_raw[b] = np.sum(A[:, m_set], axis=-1).astype(np.float32)

        fg_plausible = np.flatnonzero(cm >= np.median(cm))
        if fg_plausible.size == 0:
            fg_plausible = np.arange(n_tok)
        p_euc = int(fg_plausible[np.argmin(degrees[fg_plausible])])
        cand_euc = fg_plausible[
            np.argsort(degrees[fg_plausible], kind="mergesort")[: min(k_cand, fg_plausible.size)]
        ]
        m_euc = cand_euc[A[p_euc, cand_euc] > 0.0]
        if m_euc.size == 0:
            m_euc = np.asarray([p_euc], dtype=np.int64)
        w_m = np.maximum(cm01[m_euc], 0.1)
        euc_lost_raw[b] = ((A[:, m_euc] @ w_m) * (0.5 + 0.5 * cm01)).astype(np.float32)

        if n_tok >= 2:
            W = np.where(A >= ncut_tau, 1.0, 1e-5)
            d_inv_sqrt = 1.0 / np.sqrt(np.maximum(np.sum(W, axis=-1), 1e-12))
            M = (d_inv_sqrt[:, None] * W) * d_inv_sqrt[None, :]
            M = 0.5 * (M + M.T)
            _, evecs = sp_linalg.eigh(M, subset_by_index=[n_tok - 2, n_tok - 2], check_finite=False)
            fiedler = d_inv_sqrt * evecs[:, 0]
            avg_f = float(np.mean(fiedler))
            mask_pos = fiedler > avg_f
            pos_corners = int(np.sum(mask_pos[corners]))
            neg_corners = len(corners) - pos_corners
            if pos_corners > neg_corners or (
                pos_corners == neg_corners and int(np.sum(mask_pos)) > (n_tok // 2)
            ):
                fiedler = -fiedler
                avg_f = -avg_f
            tcut_raw[b] = (fiedler - avg_f).astype(np.float32)

            node_w = 0.25 + 0.75 * cm01
            W_euc = (
                np.exp(-np.maximum(0.0, 1.0 - A) / max(ncut_tau, 0.05))
                * np.outer(node_w, node_w)
                + 1e-5
            )
            de_inv_sqrt = 1.0 / np.sqrt(np.maximum(np.sum(W_euc, axis=-1), 1e-12))
            M_euc = (de_inv_sqrt[:, None] * W_euc) * de_inv_sqrt[None, :]
            M_euc = 0.5 * (M_euc + M_euc.T)
            _, evecs_e = sp_linalg.eigh(
                M_euc, subset_by_index=[n_tok - 2, n_tok - 2], check_finite=False
            )
            f_euc = de_inv_sqrt * evecs_e[:, 0]
            if float(np.dot(f_euc - np.mean(f_euc), cm01 - np.mean(cm01))) < 0.0:
                f_euc = -f_euc
            euc_tcut_raw[b] = (f_euc - float(np.mean(f_euc))).astype(np.float32)

    return {
        "lost": _map_signed_zero_to_half(lost_raw),
        "euc_lost": _map_signed_zero_to_half(euc_lost_raw),
        "tokencut": _map_signed_zero_to_half(tcut_raw),
        "euc_tokencut": _map_signed_zero_to_half(euc_tcut_raw),
    }


def compute_patch_maps(
    enc_seq: np.ndarray,
    prenorm_seq: np.ndarray,
    head_seq: np.ndarray,
    key_seq: np.ndarray | None = None,
    *,
    include_spectral: bool = False,
    cls_attn_seq: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute ``(B, L)`` zero-parameter foreground saliency maps from patch features."""
    maps = {}
    maps.update(_token_stats_maps(enc_seq, "enc"))
    z_pre = np.mean(np.square(prenorm_seq), axis=-1)
    maps["prenorm_cmag"] = z_pre / (1.0 + z_pre)
    maps.update(_token_stats_maps(head_seq, "head"))
    if cls_attn_seq is not None:
        maps["cls_attn"] = np.asarray(cls_attn_seq, dtype=np.float32)
    if include_spectral or key_seq is not None:
        eff_keys = prenorm_seq if key_seq is None else key_seq
        maps.update(compute_lost_and_tokencut_maps(eff_keys, maps["enc_cmag"]))
    return maps


def upsample_norm_map(patch_vec: np.ndarray, grid: int, img_size: int) -> np.ndarray:
    """Upsample 1D patch map ``(L,)`` -> ``(img_size, img_size)`` normalized to ``[0, 1]``."""
    m = patch_vec.reshape(grid, grid).astype(np.float32)
    lo, hi = float(m.min()), float(m.max())
    if hi - lo < 1e-12:
        return np.zeros((img_size, img_size), dtype=np.float32)
    m01 = (m - lo) / (hi - lo)
    u8 = np.clip(m01 * 255.0, 0.0, 255.0).astype(np.uint8)
    up = Image.fromarray(u8).resize((img_size, img_size), Image.BILINEAR)
    return np.asarray(up, dtype=np.float32) / 255.0


def otsu_threshold(smap: np.ndarray, n_bins: int = 256) -> float:
    """Per-image zero-parameter Otsu threshold on a ``[0, 1]`` saliency map."""
    hist, edges = np.histogram(np.clip(smap, 0.0, 1.0), bins=n_bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = float(hist.sum())
    if total <= 0.0:
        return 0.5
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = total - w0
    sum_all = float(np.sum(hist * centers))
    sum0 = np.cumsum(hist * centers)
    valid = (w0 > 0.0) & (w1 > 0.0)
    if not np.any(valid):
        return 0.5
    mu0 = np.where(valid, sum0 / np.maximum(w0, 1e-12), 0.0)
    mu1 = np.where(valid, (sum_all - sum0) / np.maximum(w1, 1e-12), 0.0)
    between_var = np.where(valid, w0 * w1 * np.square(mu0 - mu1), -1.0)
    max_bv = float(np.max(between_var))
    if max_bv < 0.0:
        return 0.5
    return float(np.mean(centers[between_var >= max_bv - 1e-12]))


def box_iou_xyxy(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def largest_cc_bbox(mask: np.ndarray) -> tuple[float, float, float, float]:
    """Extract tightest ``[x1, y1, x2, y2]`` around the largest connected foreground component."""
    if not np.any(mask):
        return (0.0, 0.0, 0.0, 0.0)
    labeled, n_comp = ndimage.label(mask)
    if n_comp > 1:
        sizes = ndimage.sum(mask, labeled, range(1, n_comp + 1))
        largest = int(np.argmax(sizes)) + 1
        comp = labeled == largest
    else:
        comp = mask
    ys, xs = np.nonzero(comp)
    return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))


def fast_binary_auroc(scores: np.ndarray, gt_mask: np.ndarray, n_bins: int = 64) -> float:
    """Fast histogram-based AUROC on pixel grids."""
    pos = scores[gt_mask]
    neg = scores[~gt_mask]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    pos_hist, _ = np.histogram(pos, bins=n_bins, range=(0.0, 1.0))
    neg_hist, _ = np.histogram(neg, bins=n_bins, range=(0.0, 1.0))
    pos_hist = pos_hist.astype(np.float64)
    neg_hist = neg_hist.astype(np.float64)
    cum_neg = np.cumsum(neg_hist) - 0.5 * neg_hist
    return float(np.sum(pos_hist * cum_neg) / (pos.size * neg.size))


def evaluate_checkpoint(
    weights_path: str,
    dataset_rows: list[tuple[np.ndarray, tuple[float, float, float, float]]],
    *,
    arch: str = "vit_small",
    patch_size: int = 16,
    img_size: int = 224,
    batch_size: int = 128,
    attn_softmax_mode: str = "barron",
    explicit_attn_mode: bool = False,
    pos_embed_interpolate: bool | None = None,
    cls_mask_patch_queries: bool | None = None,
    fixed_thresholds: dict[str, float] | None = None,
) -> dict:
    ckpt, meta = load_checkpoint(weights_path, weights_only=True)
    params, batch_stats = ckpt["params"], ckpt.get("batch_stats", {})
    del ckpt
    emb_dims, num_classes = infer_ckpt_dims(params)
    pos_base_grid = None
    use_interp = bool(pos_embed_interpolate) if pos_embed_interpolate is not None else True
    train_img_size = img_size
    if meta:
        if meta.get("arch") is not None:
            arch = meta["arch"]
        if meta.get("vit_patch_size") is not None:
            patch_size = int(meta["vit_patch_size"])
        if not explicit_attn_mode and meta.get("attn_softmax_mode") is not None:
            attn_softmax_mode = meta["attn_softmax_mode"]
        if pos_embed_interpolate is None and meta.get("pos_embed_interpolate") is not None:
            use_interp = bool(meta["pos_embed_interpolate"])
        if meta.get("img_size") is not None:
            train_img_size = int(meta["img_size"])
    if use_interp:
        pos_base_grid = int(train_img_size) // int(patch_size)

    has_cls = "cls_token" in params or bool((meta or {}).get("use_cls_token", True))
    if cls_mask_patch_queries is not None:
        cls_mask_pq = bool(has_cls and cls_mask_patch_queries)
    else:
        cls_mask_pq = bool(has_cls and (meta or {}).get("cls_mask_patch_queries", True))
    has_cls_head = "cls_mlp_head_1" in params or "cls_head_linear" in params
    has_roi = "roi_pred_proj" in params
    mlp_hidden = int((meta or {}).get("mlp_head_hidden_dim") or 0)
    if isinstance(params.get("mlp_head_1"), dict) and "kernel" in params["mlp_head_1"]:
        mlp_hidden = int(params["mlp_head_1"]["kernel"].shape[-1])

    model = MODEL_CLASSES[arch](
        num_classes=num_classes,
        out_dims=emb_dims,
        mlp_head_hidden_dim=mlp_hidden,
        patch_size=patch_size,
        token_head=True,
        use_cls_token=has_cls,
        cls_head=has_cls_head,
        cls_mask_patch_queries=cls_mask_pq,
        roi_head=has_roi,
        pooling="certainty",
        pos_embed_base_grid=pos_base_grid,
        attn_softmax_mode=attn_softmax_mode,
        dtype="float32",
    )
    extract_fn = build_eval_fn(
        model,
        params,
        batch_stats,
        return_keys=True,
        return_cls_attn=has_cls,
    )
    grid = img_size // patch_size
    n_samples = len(dataset_rows)

    map_metrics = {}
    for start in range(0, n_samples, batch_size):
        chunk = dataset_rows[start : start + batch_size]
        imgs = np.stack([c[0] for c in chunk], axis=0)
        ext_out = extract_fn(jnp.asarray(imgs))
        if has_cls:
            enc_seq, prenorm_seq, head_seq, key_seq, cls_attn_seq = ext_out
        else:
            enc_seq, prenorm_seq, head_seq, key_seq = ext_out
            cls_attn_seq = None
        batch_maps = compute_patch_maps(
            np.asarray(enc_seq),
            np.asarray(prenorm_seq),
            np.asarray(head_seq),
            np.asarray(key_seq),
            cls_attn_seq=(np.asarray(cls_attn_seq) if cls_attn_seq is not None else None),
        )
        for mname, pmaps in batch_maps.items():
            if mname not in map_metrics:
                map_metrics[mname] = {
                    "auroc": [],
                    "mask_iou": {t: [] for t in THRESHOLDS},
                    "box_iou": {t: [] for t in THRESHOLDS},
                    "inv_box_iou": {t: [] for t in THRESHOLDS},
                    "otsu_box_iou": [],
                }
            rec = map_metrics[mname]
            for i, (_im, gt_box) in enumerate(chunk):
                smap = upsample_norm_map(pmaps[i], grid, img_size)
                gx1, gy1, gx2, gy2 = [int(round(v)) for v in gt_box]
                gt_mask = np.zeros((img_size, img_size), dtype=bool)
                gt_mask[max(0, gy1) : min(img_size, gy2), max(0, gx1) : min(img_size, gx2)] = True
                rec["auroc"].append(fast_binary_auroc(smap, gt_mask))
                t_otsu = otsu_threshold(smap)
                rec["otsu_box_iou"].append(box_iou_xyxy(largest_cc_bbox(smap >= t_otsu), gt_box))
                for t in THRESHOLDS:
                    pred_mask = smap >= t
                    inter = float(np.logical_and(pred_mask, gt_mask).sum())
                    union = float(np.logical_or(pred_mask, gt_mask).sum())
                    rec["mask_iou"][t].append(inter / union if union > 0 else 0.0)
                    pred_box = largest_cc_bbox(pred_mask)
                    rec["box_iou"][t].append(box_iou_xyxy(pred_box, gt_box))
                    inv_box = largest_cc_bbox((1.0 - smap) >= t)
                    rec["inv_box_iou"][t].append(box_iou_xyxy(inv_box, gt_box))

    summary = {"weights": weights_path, "n_samples": n_samples, "maps": {}}
    for mname, rec in map_metrics.items():
        aurocs = np.asarray(rec["auroc"], dtype=np.float64)
        mean_auroc = float(np.nanmean(aurocs))
        best_mask_t = max(THRESHOLDS, key=lambda t: float(np.mean(rec["mask_iou"][t])))
        best_box_t = max(THRESHOLDS, key=lambda t: float(np.mean(rec["box_iou"][t])))
        box_ious = np.asarray(rec["box_iou"][best_box_t], dtype=np.float64)
        best_inv_t = max(THRESHOLDS, key=lambda t: float(np.mean(rec["inv_box_iou"][t])))
        inv_ious = np.asarray(rec["inv_box_iou"][best_inv_t], dtype=np.float64)
        fixed50_ious = np.asarray(rec["box_iou"][0.50], dtype=np.float64)
        otsu_ious = np.asarray(rec["otsu_box_iou"], dtype=np.float64)

        entry = {
            "pixel_auroc": mean_auroc,
            "best_mask_iou": float(np.mean(rec["mask_iou"][best_mask_t])),
            "best_mask_thresh": best_mask_t,
            "best_box_iou": float(np.mean(box_ious)),
            "corloc_50": float(np.mean(box_ious >= 0.5)),
            "best_box_thresh": best_box_t,
            "fixed50_box_iou": float(np.mean(fixed50_ious)),
            "fixed50_corloc_50": float(np.mean(fixed50_ious >= 0.5)),
            "otsu_box_iou": float(np.mean(otsu_ious)),
            "otsu_corloc_50": float(np.mean(otsu_ious >= 0.5)),
            "inv_corloc_50": float(np.mean(inv_ious >= 0.5)),
        }
        if fixed_thresholds is not None and mname in fixed_thresholds:
            tr_t = fixed_thresholds[mname]
            tr_ious = np.asarray(rec["box_iou"][tr_t], dtype=np.float64)
            entry["train_selected_thresh"] = float(tr_t)
            entry["train_selected_box_iou"] = float(np.mean(tr_ious))
            entry["train_selected_corloc_50"] = float(np.mean(tr_ious >= 0.5))
        summary["maps"][mname] = entry
    return summary


def load_cub_rows(
    split: str = "test", img_size: int = 224, max_samples: int = 0
) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    ds = hf_load_dataset("bentrevett/caltech-ucsd-birds-200-2011", split=split)
    n = len(ds) if max_samples <= 0 else min(len(ds), max_samples)
    rows = []
    for i in range(n):
        row = ds[i]
        pil_im = row["image"].convert("RGB")
        w, h = pil_im.size
        x1, y1, x2, y2 = row["bbox"]
        sx = img_size / max(float(w), 1.0)
        sy = img_size / max(float(h), 1.0)
        scaled_box = (
            float(np.clip(x1 * sx, 0.0, img_size)),
            float(np.clip(y1 * sy, 0.0, img_size)),
            float(np.clip(x2 * sx, 0.0, img_size)),
            float(np.clip(y2 * sy, 0.0, img_size)),
        )
        im_arr = np.asarray(pil_im.resize((img_size, img_size), Image.BICUBIC), dtype=np.uint8)
        rows.append((im_arr, scaled_box))
    return rows


def load_cub_test_rows(
    img_size: int = 224, max_samples: int = 0
) -> list[tuple[np.ndarray, tuple[float, float, float, float]]]:
    return load_cub_rows(split="test", img_size=img_size, max_samples=max_samples)


def main():
    ap = argparse.ArgumentParser(description="Zero-shot dense localization on CUB-200-2011")
    ap.add_argument(
        "--weights",
        nargs="+",
        required=True,
        help="One or more checkpoint paths (.safetensors, .pkl, or hf:// URI)",
    )
    ap.add_argument("--labels", nargs="*", default=None, help="Optional short labels matching --weights")
    ap.add_argument("--arch", default="vit_small")
    ap.add_argument("--patch_size", type=int, default=16)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--max_samples", type=int, default=0, help="0 = full 5,794 test split")
    ap.add_argument(
        "--select_thresholds_on_train",
        action="store_true",
        default=False,
        help="Select per-map thresholds strictly on CUB train split (zero test peek) before scoring test.",
    )
    ap.add_argument("--attn_softmax_mode", default="barron", choices=["barron", "standard"])
    ap.add_argument(
        "--pos_embed_interpolate",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=None,
    )
    ap.add_argument(
        "--cls_mask_patch_queries",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=None,
    )
    ap.add_argument("--output_json", default="")
    ap.add_argument("--use_trackio", action="store_true", default=True)
    ap.add_argument("--no_trackio", action="store_false", dest="use_trackio")
    ap.add_argument("--project", default="sinter-ssl-eval")
    ap.add_argument("--run_name", default="cub200-dense-localization")
    args = ap.parse_args()

    labels = (
        args.labels
        if args.labels and len(args.labels) == len(args.weights)
        else [os.path.basename(os.path.dirname(w)) or os.path.basename(w) for w in args.weights]
    )

    print(f"Loading CUB-200-2011 test split (max_samples={args.max_samples or 'all'})...")
    rows = load_cub_test_rows(img_size=args.img_size, max_samples=args.max_samples)
    print(f"Loaded {len(rows)} CUB-200 test images at {args.img_size}x{args.img_size}.")

    train_rows = None
    if args.select_thresholds_on_train:
        print("Loading CUB-200-2011 train split for zero-test-peek threshold selection...")
        train_rows = load_cub_rows(split="train", img_size=args.img_size, max_samples=args.max_samples)
        print(f"Loaded {len(train_rows)} CUB-200 train images.")

    if args.use_trackio:
        init_tracker(
            config=args,
            project=args.project,
            name=args.run_name,
            config_dict=vars(args),
        )

    explicit_attn_mode = any(
        tok == "--attn_softmax_mode" or tok.startswith("--attn_softmax_mode=")
        for tok in sys.argv[1:]
    )
    all_results = {}
    try:
        for label, wpath in zip(labels, args.weights):
            print(f"\n=== Evaluating {label} ({wpath}) ===")
            fixed_t = None
            if train_rows is not None:
                tr_res = evaluate_checkpoint(
                    wpath,
                    train_rows,
                    arch=args.arch,
                    patch_size=args.patch_size,
                    img_size=args.img_size,
                    batch_size=args.batch_size,
                    attn_softmax_mode=args.attn_softmax_mode,
                    explicit_attn_mode=explicit_attn_mode,
                    pos_embed_interpolate=args.pos_embed_interpolate,
                    cls_mask_patch_queries=args.cls_mask_patch_queries,
                )
                fixed_t = {
                    mname: mvals["best_box_thresh"]
                    for mname, mvals in tr_res["maps"].items()
                }
            res = evaluate_checkpoint(
                wpath,
                rows,
                arch=args.arch,
                patch_size=args.patch_size,
                img_size=args.img_size,
                batch_size=args.batch_size,
                attn_softmax_mode=args.attn_softmax_mode,
                explicit_attn_mode=explicit_attn_mode,
                pos_embed_interpolate=args.pos_embed_interpolate,
                cls_mask_patch_queries=args.cls_mask_patch_queries,
                fixed_thresholds=fixed_t,
            )
            all_results[label] = res
            flat_log = {}
            print(
                f"  {'map':16s} | {'AUROC':>7s} | {'Fix50':>7s} | {'Otsu':>7s} | "
                f"{'BoxIoU':>7s} | {'CorLoc@0.5':>10s}"
            )
            for mname, mvals in res["maps"].items():
                print(
                    f"  {mname:16s} | {mvals['pixel_auroc']*100:6.2f}% | "
                    f"{mvals['fixed50_corloc_50']*100:6.2f}% | "
                    f"{mvals['otsu_corloc_50']*100:6.2f}% | "
                    f"{mvals['best_box_iou']*100:6.2f}% | {mvals['corloc_50']*100:9.2f}%"
                )
                for k, v in mvals.items():
                    flat_log[f"cub/{label}/{mname}/{k}"] = v
            if args.use_trackio:
                log_metrics(flat_log)
    finally:
        if args.use_trackio:
            finish_tracker()

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        tmp_json = f"{args.output_json}.tmp.{os.getpid()}"
        with open(tmp_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2)
        os.replace(tmp_json, args.output_json)
        print(f"\nSaved localization results to {args.output_json}")


if __name__ == "__main__":
    main()
