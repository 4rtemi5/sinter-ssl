# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Empirical Softmax-Collapse & Logit-Margin Audit (Barron, arXiv:2610.31642).

Measures exact ``bfloat16`` logit margins ``Delta_z = z_(1) - z_(2)`` across all
Transformer self-attention layers (``normalize_qk=True``) and online probe readouts
on real dataset images, comparing standard ``bfloat16``/``float32`` ``log_softmax``
against Barron's collapse-free ``barron_log_softmax``.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.40")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import src.vit as vit_mod  # noqa: E402
from src.augmentations import normalize  # noqa: E402
from src.barron_softmax import barron_log_softmax  # noqa: E402
from src.checkpointing import MODEL_CLASSES, load_checkpoint  # noqa: E402
from src.dataset import get_np_dataset, load_dataset  # noqa: E402
from src.tracking import finish_tracker, init_tracker, log_metrics  # noqa: E402

C16_BF16 = float(np.log(256.0))       # ~5.545177 (bfloat16 1 + exp(-m) == 1)
C32_FP32 = float(np.log(16777216.0))  # ~16.63553 (float32 1 + exp(-m) == 1)


def row_margin_and_collapse(logits_bf16: jax.Array) -> dict[str, float]:
    """Compute margin & Softmax-Collapse statistics (``log_softmax_max == 0``)."""
    z_bf16 = logits_bf16.astype(jnp.bfloat16)
    z_f32 = z_bf16.astype(jnp.float32)
    top2 = jax.lax.top_k(z_f32, k=2)[0]
    has_pair = jnp.isfinite(top2[..., 0]) & jnp.isfinite(top2[..., 1])
    margins = jnp.where(
        has_pair,
        jnp.where(has_pair, top2[..., 0], 0.0) - jnp.where(has_pair, top2[..., 1], 0.0),
        0.0,
    )

    ls_std_bf16 = jax.nn.log_softmax(z_bf16, axis=-1)
    ls_std_fp32 = jax.nn.log_softmax(z_f32, axis=-1)
    ls_barron_bf16 = barron_log_softmax(z_bf16, axis=-1, upcast_low_precision=False)
    ls_barron = barron_log_softmax(z_f32, axis=-1)

    std_bf16_collapsed = jnp.max(ls_std_bf16, axis=-1) == jnp.asarray(0.0, dtype=jnp.bfloat16)
    std_fp32_collapsed = jnp.max(ls_std_fp32, axis=-1) == jnp.asarray(0.0, dtype=jnp.float32)
    barron_bf16_collapsed = jnp.max(ls_barron_bf16, axis=-1) == jnp.asarray(0.0, dtype=jnp.bfloat16)
    barron_collapsed = jnp.max(ls_barron, axis=-1) == jnp.asarray(0.0, dtype=jnp.float32)

    m_np = np.asarray(margins, dtype=np.float64).ravel()
    return {
        "n_rows": int(m_np.size),
        "margin_p50": float(np.percentile(m_np, 50)),
        "margin_p99": float(np.percentile(m_np, 99)),
        "margin_max": float(np.max(m_np)),
        "frac_margin_gt_c16": float(jnp.mean((margins > C16_BF16).astype(jnp.float32))),
        "frac_margin_gt_c32": float(jnp.mean((margins > C32_FP32).astype(jnp.float32))),
        "std_bf16_collapsed_frac": float(jnp.mean(std_bf16_collapsed.astype(jnp.float32))),
        "std_fp32_collapsed_frac": float(jnp.mean(std_fp32_collapsed.astype(jnp.float32))),
        "barron_bf16_native_collapsed_frac": float(jnp.mean(barron_bf16_collapsed.astype(jnp.float32))),
        "barron_collapsed_frac": float(jnp.mean(barron_collapsed.astype(jnp.float32))),
    }


def audit_checkpoint(
    weights_path: str,
    config_name: str,
    arch: str,
    patch_size: int,
    pooling: str,
    emb_dims: int,
    n_images: int = 256,
    cls_mask_patch_queries: bool | None = None,
) -> dict:
    variables, meta = load_checkpoint(weights_path, weights_only=True)
    if meta:
        if meta.get("arch") is not None:
            arch = meta["arch"]
        if meta.get("vit_patch_size") is not None:
            patch_size = int(meta["vit_patch_size"])
        if meta.get("pooling") is not None:
            pooling = meta["pooling"]
        if meta.get("emb_dims") is not None:
            emb_dims = int(meta["emb_dims"])

    cfg = importlib.import_module(f"configs.{config_name}").get_config()
    ds = load_dataset(
        split="test",
        dataset=cfg.dataset,
        img_size=cfg.img_size,
        base_size=cfg.base_size,
        batch_size=min(n_images, 256),
        augs=None,
        seed=42,
        center_crop=True,
        shuffle=False,
        use_bbox_crop=bool(getattr(cfg, "use_bbox_crop", False)),
    )
    batch = next(iter(get_np_dataset(ds)))
    imgs = normalize(
        jnp.asarray(batch["images"][:n_images], dtype=jnp.float32) / 255.0
    ).astype(jnp.bfloat16)

    captured_qks: list[jax.Array] = []
    orig_barron_attn = vit_mod.barron_dot_product_attention

    @functools.wraps(orig_barron_attn)
    def _capturing_attn(query, key, value, bias=None, mask=None, **kwargs):
        scale = 1.0 / jnp.sqrt(query.shape[-1]).astype(query.dtype)
        attn_logits = jnp.einsum("...qhd,...khd->...hqk", query, key) * scale
        if bias is not None:
            attn_logits = attn_logits + bias
        if mask is not None:
            attn_logits = jnp.where(
                mask, attn_logits, jnp.full_like(attn_logits, -jnp.inf)
            )
        captured_qks.append(attn_logits)
        return orig_barron_attn(
            query, key, value, bias=bias, mask=mask, **kwargs
        )

    params = variables["params"]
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
    if isinstance(params.get("mlp_head_out"), dict) and "kernel" in params["mlp_head_out"]:
        emb_dims = int(params["mlp_head_out"]["kernel"].shape[-1])
    num_classes = (
        int(params["head_linear"]["kernel"].shape[-1])
        if isinstance(params.get("head_linear"), dict)
        and "kernel" in params["head_linear"]
        else int((meta or {}).get("num_classes") or cfg.num_classes)
    )
    use_interp = bool((meta or {}).get("pos_embed_interpolate", True))
    train_img_size = int((meta or {}).get("img_size") or cfg.img_size or 224)
    pos_base_grid = (train_img_size // patch_size) if use_interp else None

    model = MODEL_CLASSES[arch](
        num_classes=num_classes,
        out_dims=emb_dims,
        mlp_head_hidden_dim=mlp_hidden,
        dtype="bfloat16",
        patch_size=patch_size,
        use_cls_token=has_cls,
        cls_head=has_cls_head,
        cls_mask_patch_queries=cls_mask_pq,
        roi_head=has_roi,
        pooling=pooling,
        pos_embed_base_grid=pos_base_grid,
        attn_softmax_mode="barron",
        use_remat=False,
    )

    apply_vars = {"params": params}
    if "batch_stats" in variables and variables["batch_stats"] is not None:
        apply_vars["batch_stats"] = variables["batch_stats"]

    vit_mod.barron_dot_product_attention = _capturing_attn
    try:
        out = model.apply(apply_vars, imgs, train=False)
    finally:
        vit_mod.barron_dot_product_attention = orig_barron_attn

    probe_logits = out[1]
    probe_stats = row_margin_and_collapse(probe_logits)

    layer_stats = {}
    max_layer_margin = 0.0
    worst_layer = -1
    total_std_bf16_collapsed = 0
    total_std_fp32_collapsed = 0
    total_bar_bf16_collapsed = 0
    total_bar_collapsed = 0
    total_rows = 0
    for idx, qk in enumerate(captured_qks):
        st = row_margin_and_collapse(qk)
        layer_stats[f"layer_{idx:02d}"] = st
        if st["margin_max"] > max_layer_margin:
            max_layer_margin = st["margin_max"]
            worst_layer = idx
        total_std_bf16_collapsed += int(round(st["std_bf16_collapsed_frac"] * st["n_rows"]))
        total_std_fp32_collapsed += int(round(st["std_fp32_collapsed_frac"] * st["n_rows"]))
        total_bar_bf16_collapsed += int(round(st["barron_bf16_native_collapsed_frac"] * st["n_rows"]))
        total_bar_collapsed += int(round(st["barron_collapsed_frac"] * st["n_rows"]))
        total_rows += st["n_rows"]

    return {
        "weights": weights_path,
        "arch": arch,
        "cls_mask_patch_queries": cls_mask_pq,
        "n_images": int(imgs.shape[0]),
        "c16_bf16_threshold": C16_BF16,
        "c32_fp32_threshold": C32_FP32,
        "worst_attn_layer": worst_layer,
        "max_attn_margin": max_layer_margin,
        "total_attn_rows": total_rows,
        "total_std_bf16_collapsed_rows": total_std_bf16_collapsed,
        "total_std_bf16_collapsed_pct": (100.0 * total_std_bf16_collapsed / max(total_rows, 1)),
        "total_std_fp32_collapsed_rows": total_std_fp32_collapsed,
        "total_std_fp32_collapsed_pct": (100.0 * total_std_fp32_collapsed / max(total_rows, 1)),
        "total_barron_bf16_native_collapsed_rows": total_bar_bf16_collapsed,
        "total_barron_bf16_native_collapsed_pct": (100.0 * total_bar_bf16_collapsed / max(total_rows, 1)),
        "total_barron_collapsed_rows": total_bar_collapsed,
        "total_barron_collapsed_pct": (100.0 * total_bar_collapsed / max(total_rows, 1)),
        "probe_logits": probe_stats,
        "layers": layer_stats,
    }


def main():
    ap = argparse.ArgumentParser(
        description="Audit bfloat16 Softmax Collapse (Barron, arXiv:2610.31642)"
    )
    ap.add_argument("--weights", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--config", default="in1k")
    ap.add_argument("--arch", default="vit_small")
    ap.add_argument("--vit_patch_size", type=int, default=16)
    ap.add_argument("--pooling", default="certainty")
    ap.add_argument("--emb_dims", type=int, default=512)
    ap.add_argument(
        "--cls_mask_patch_queries",
        type=lambda v: v.lower() in ("true", "1", "yes"),
        default=None,
    )
    ap.add_argument("--n_images", type=int, default=256)
    ap.add_argument("--output_json", default="")
    ap.add_argument("--use_trackio", action="store_true", default=True)
    ap.add_argument("--no_trackio", action="store_false", dest="use_trackio")
    ap.add_argument("--project", default="sinter-ssl-eval")
    ap.add_argument("--run_name", default="")
    args = ap.parse_args()

    labels = (
        args.labels
        if args.labels and len(args.labels) == len(args.weights)
        else [os.path.basename(os.path.dirname(w)) or os.path.basename(w) for w in args.weights]
    )
    if args.use_trackio:
        init_tracker(
            args,
            project=args.project,
            name=args.run_name or None,
            default_name="barron-softmax-margin-audit",
        )

    results = {}
    try:
        for lbl, wp in zip(labels, args.weights):
            res = audit_checkpoint(
                wp,
                config_name=args.config,
                arch=args.arch,
                patch_size=args.vit_patch_size,
                pooling=args.pooling,
                emb_dims=args.emb_dims,
                n_images=args.n_images,
                cls_mask_patch_queries=args.cls_mask_patch_queries,
            )
            results[lbl] = res
            print(
                f"[{lbl}] max_attn_margin={res['max_attn_margin']:.3f} (layer {res['worst_attn_layer']}, "
                f"c_16={C16_BF16:.2f}, c_32={C32_FP32:.2f}) | "
                f"std_bf16_collapsed={res['total_std_bf16_collapsed_rows']}/{res['total_attn_rows']} "
                f"({res['total_std_bf16_collapsed_pct']:.4f}%) | "
                f"std_fp32_collapsed={res['total_std_fp32_collapsed_rows']} | "
                f"barron_bf16_native_collapsed={res['total_barron_bf16_native_collapsed_rows']} | "
                f"barron_collapsed={res['total_barron_collapsed_rows']} | "
                f"probe_max_margin={res['probe_logits']['margin_max']:.3f} "
                f"(std_bf16={res['probe_logits']['std_bf16_collapsed_frac']*100:.2f}% -> "
                f"barron_bf16={res['probe_logits']['barron_bf16_native_collapsed_frac']*100:.2f}% / "
                f"barron_fp32={res['probe_logits']['barron_collapsed_frac']*100:.2f}%)"
            )
            if args.use_trackio:
                log_metrics(
                    {
                        f"barron_audit/{lbl}/max_attn_margin": res["max_attn_margin"],
                        f"barron_audit/{lbl}/std_bf16_collapsed_pct": res["total_std_bf16_collapsed_pct"],
                        f"barron_audit/{lbl}/std_fp32_collapsed_pct": res["total_std_fp32_collapsed_pct"],
                        f"barron_audit/{lbl}/barron_bf16_native_collapsed_pct": res["total_barron_bf16_native_collapsed_pct"],
                        f"barron_audit/{lbl}/barron_collapsed_pct": res["total_barron_collapsed_pct"],
                        f"barron_audit/{lbl}/probe_max_margin": res["probe_logits"]["margin_max"],
                        f"barron_audit/{lbl}/probe_std_bf16_collapsed_pct": res["probe_logits"]["std_bf16_collapsed_frac"] * 100.0,
                        f"barron_audit/{lbl}/probe_barron_bf16_native_collapsed_pct": res["probe_logits"]["barron_bf16_native_collapsed_frac"] * 100.0,
                        f"barron_audit/{lbl}/probe_barron_collapsed_pct": res["probe_logits"]["barron_collapsed_frac"] * 100.0,
                    }
                )
        if args.output_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
            tmp_json = f"{args.output_json}.tmp.{os.getpid()}"
            with open(tmp_json, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, sort_keys=True)
            os.replace(tmp_json, args.output_json)
            print(f"Saved Barron Softmax audit to {args.output_json}")
    finally:
        if args.use_trackio:
            finish_tracker()


if __name__ == "__main__":
    main()
