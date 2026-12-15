# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""ViT model factory, self-describing checkpoint I/O (.pkl & .safetensors + hf://), and float64 manifold weight soups."""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
import pickle
from typing import Any

from src import vit

SAFETENSORS_EXT = ".safetensors"
SAFETENSORS_META_KEY = "sinter_meta"

# Path/host-specific metadata keys stripped before embedding into portable .safetensors headers.
_UNSAFE_META_KEYS = frozenset(
    {
        "soup_sources",
        "checkpoint_dir",
        "output_dir",
        "resume_from",
        "model_weights",
        "trackio_dir",
        "trackio_project",
        "data_dir",
        "cache_dir",
    }
)

MODEL_CLASSES = {
    "vit_tiny": vit.ViT_Tiny,
    "vit_small": vit.ViT_Small,
    "vit_base": vit.ViT_Base,
    "vit_large": vit.ViT_Large,
}

# Architecture/structural keys auto-restored onto evaluation configs from sidecars.
METADATA_CONFIG_KEYS = (
    "arch",
    "dataset",
    "num_classes",
    "img_size",
    "base_size",
    "use_bbox_crop",
    "vit_patch_size",
    "emb_dims",
    "mlp_head_hidden_dim",
    "compute_dtype",
    "pooling",
    "pos_embed_interpolate",
    "attn_softmax_mode",
    "use_cls_token",
    "cls_mask_patch_queries",
    "cls_loss_weight",
    "roi_align_weight",
)


def build_model_from_config(
    config: Any,
    *,
    num_classes_override: int | None = None,
    out_dims_override: int | None = None,
    params_hint: dict | None = None,
):
    """Instantiate the configured Sinter-SSL VisionTransformer."""
    arch = str(config.arch)
    if arch not in MODEL_CLASSES:
        raise ValueError(
            f"Unsupported architecture {arch!r}; expected one of {tuple(MODEL_CLASSES)}."
        )

    num_classes = (
        config.num_classes if num_classes_override is None else num_classes_override
    )
    out_dims = config.emb_dims if out_dims_override is None else out_dims_override
    if (
        num_classes_override is None
        and isinstance(params_hint, dict)
        and isinstance(params_hint.get("head_linear"), dict)
        and "kernel" in params_hint["head_linear"]
    ):
        num_classes = int(params_hint["head_linear"]["kernel"].shape[-1])
    if (
        out_dims_override is None
        and isinstance(params_hint, dict)
        and isinstance(params_hint.get("mlp_head_out"), dict)
        and "kernel" in params_hint["mlp_head_out"]
    ):
        out_dims = int(params_hint["mlp_head_out"]["kernel"].shape[-1])

    pos_base_grid = None
    if getattr(config, "pos_embed_interpolate", True):
        train_img_size = (
            getattr(config, "_train_img_size", None) or config.img_size or 224
        )
        patch_sz = config.vit_patch_size or 16
        pos_base_grid = int(train_img_size) // int(patch_sz)

    has_cls = bool(getattr(config, "use_cls_token", True)) or (
        isinstance(params_hint, dict) and "cls_token" in params_hint
    )
    cls_mask_pq = bool(has_cls and getattr(config, "cls_mask_patch_queries", True))
    has_cls_head = (
        has_cls and float(getattr(config, "cls_loss_weight", 0.0)) > 0.0
    ) or (
        isinstance(params_hint, dict)
        and ("cls_mlp_head_1" in params_hint or "cls_head_linear" in params_hint)
    )
    has_roi = float(getattr(config, "roi_align_weight", 0.0) or 0.0) > 0.0 or (
        isinstance(params_hint, dict) and "roi_pred_proj" in params_hint
    )
    mlp_hidden = int(getattr(config, "mlp_head_hidden_dim", 0) or 0)
    if isinstance(params_hint, dict):
        for hk in ("mlp_head_1", "cls_mlp_head_1"):
            if isinstance(params_hint.get(hk), dict) and "kernel" in params_hint[hk]:
                mlp_hidden = int(params_hint[hk]["kernel"].shape[-1])
                break

    return MODEL_CLASSES[arch](
        num_classes=num_classes,
        out_dims=out_dims,
        mlp_head_hidden_dim=mlp_hidden,
        dtype=config.compute_dtype,
        patch_size=config.vit_patch_size,
        use_cls_token=has_cls,
        cls_head=has_cls_head,
        cls_mask_patch_queries=cls_mask_pq,
        roi_head=has_roi,
        pooling=config.pooling,
        probe_pooling=getattr(config, "_train_pooling", None),
        pos_embed_base_grid=pos_base_grid,
        attn_softmax_mode=getattr(config, "attn_softmax_mode", "barron"),
        drop_path_rate=getattr(config, "vit_drop_path", 0.0),
    )


def is_safetensors_path(weights_path: str) -> bool:
    """Return True if ``weights_path`` refers to a ``.safetensors`` file."""
    return str(weights_path).lower().endswith(SAFETENSORS_EXT)


def resolve_weights_path(weights_path: str) -> str:
    """Resolve a local path or ``hf://<namespace>/<repo>[@rev]/<filename>`` URI to a local file."""
    path_str = str(weights_path)
    if not path_str.startswith("hf://"):
        return path_str

    from huggingface_hub import hf_hub_download

    spec = path_str[len("hf://") :].strip("/")
    parts = spec.split("/")
    if len(parts) < 3:
        raise ValueError(
            "Invalid hf:// weights URI. Expected "
            "'hf://<namespace>/<repo>[@revision]/<filename>', "
            f"got {weights_path!r}."
        )
    owner, repo_part = parts[0], parts[1]
    filename = "/".join(parts[2:])
    revision = None
    if "@" in repo_part:
        repo_part, revision = repo_part.split("@", 1)
    repo_id = f"{owner}/{repo_part}"
    return str(hf_hub_download(repo_id=repo_id, filename=filename, revision=revision))


def meta_path_for_weights(weights_path: str) -> str:
    return f"{weights_path}.meta.json"


def ema_companion_path(weights_path: str) -> str:
    """Return the companion EMA checkpoint path corresponding to ``weights_path``."""
    d, base = os.path.split(weights_path)
    if (
        "_ssl_model_weight_ema" in base
        or base.endswith("_ema.pkl")
        or base.endswith("_ema.safetensors")
        or "_ema_" in base
        or base.startswith("ema_ep")
    ):
        return weights_path
    if "_ssl_model_weight" in base:
        ema_base = base.replace("_ssl_model_weight", "_ssl_model_weight_ema", 1)
    elif base.startswith("weight_ep"):
        ema_base = "ema_" + base[len("weight_") :]
    elif base.endswith(".pkl"):
        ema_base = base[:-4] + "_ema.pkl"
    elif base.endswith(SAFETENSORS_EXT):
        ema_base = base[: -len(SAFETENSORS_EXT)] + "_ema" + SAFETENSORS_EXT
    else:
        ema_base = base + "_ema"
    return os.path.join(d, ema_base)


def sanitize_checkpoint_metadata(meta: Mapping[str, Any] | None) -> dict[str, Any]:
    """Strip local filesystem paths and machine-specific fields for portable export."""
    if not meta:
        return {"schema_version": 1, "has_opt_state": False, "has_train_state": False}

    def _looks_like_local_path(val: str) -> bool:
        return (
            val.startswith(("/", "./", "../", "~/", "file://"))
            or "/home/" in val
            or "/Users/" in val
            or "C:\\Users\\" in val
        )

    clean: dict[str, Any] = {}
    for k, v in meta.items():
        ks = str(k)
        if ks in _UNSAFE_META_KEYS or ks.endswith(
            ("_dir", "_path", "_file", "_sources")
        ):
            continue
        if isinstance(v, str) and _looks_like_local_path(v):
            continue
        if isinstance(v, list) and any(
            isinstance(item, str) and _looks_like_local_path(item) for item in v
        ):
            continue
        if isinstance(v, Mapping):
            clean[ks] = sanitize_checkpoint_metadata(v)
        else:
            clean[ks] = v

    clean.setdefault("schema_version", 1)
    clean["has_opt_state"] = False
    clean["has_train_state"] = False
    return clean


def _flatten_tensor_tree(tree: Any, prefix: str) -> dict[str, Any]:
    import numpy as np

    out: dict[str, Any] = {}
    if not tree:
        return out

    def _walk(node: Any, path: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                if "/" in ks:
                    raise ValueError(f"Tensor key segment cannot contain '/': {ks!r}")
                _walk(v, f"{path}/{ks}")
        else:
            out[path] = np.ascontiguousarray(np.asarray(node))

    _walk(tree, prefix)
    return out


def _unflatten_tensor_tree(flat: Mapping[str, Any]) -> dict[str, Any]:
    root: dict[str, Any] = {}
    for key, val in flat.items():
        parts = key.split("/")
        cur = root
        for part in parts[:-1]:
            nxt = cur.get(part)
            if nxt is None:
                nxt = {}
                cur[part] = nxt
            cur = nxt
        cur[parts[-1]] = val
    return root


def checkpoint_meta_from_config(
    config: Any, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    meta: dict[str, Any] = {"schema_version": 1}
    for k in METADATA_CONFIG_KEYS:
        if hasattr(config, k):
            meta[k] = getattr(config, k)
    for opt_k in (
        "mag_gate_mode",
        "mag_gate_cmax",
        "pos_scale_mode",
        "probe_ce_mode",
        "ssl_bce_mode",
        "multi_crop",
        "n_global_crops",
        "n_local_crops",
        "local_crop_size",
        "preserve_aspect_canvas",
        "crop_area_weighting",
        "ws_self_attention",
        "cls_sharp_temp",
        "cls_use_local_temp",
        "cls_repel_shield",
        "cls_repel_gamma",
        "cls_repel_quantile_cap",
        "cls_area_weight_pos",
        "cls_center_loss_weight",
        "cls_loo_pos",
        "vit_drop_path",
        "vit_drop_path_warmup_ramp",
        "vit_drop_path_ramp_epochs",
        "ema_decay",
        "ema_decay_end",
        "epochs",
        "warmup_epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "seed",
        "trackio_log_traces",
        "kernel_standardization",
        "pin_encoder_norm_affine",
        "ssl_grad_clip_norm",
        "adam_max_update_rms",
    ):
        if hasattr(config, opt_k):
            meta[opt_k] = getattr(config, opt_k)
    if extra:
        meta.update(extra)
    return meta


def save_safetensors(
    weights_path: str,
    params: Any,
    batch_stats: Any,
    config: Any = None,
    extra_meta: dict[str, Any] | None = None,
    *,
    write_meta_sidecar: bool = False,
) -> str:
    """Atomically write a self-contained ``.safetensors`` file with sanitized metadata header."""
    import jax
    from safetensors.numpy import save_file

    ckpt_dir = os.path.dirname(os.path.abspath(weights_path))
    os.makedirs(ckpt_dir, exist_ok=True)

    host_params = jax.device_get(params)
    host_bstats = jax.device_get(batch_stats) if batch_stats else {}

    tensors: dict[str, Any] = {}
    tensors.update(_flatten_tensor_tree(host_params, "params"))
    tensors.update(_flatten_tensor_tree(host_bstats, "batch_stats"))
    if not tensors:
        raise ValueError("Cannot save an empty checkpoint to safetensors.")

    raw_meta = (
        checkpoint_meta_from_config(config, extra=extra_meta)
        if config is not None
        else dict(extra_meta or {})
    )
    clean_meta = sanitize_checkpoint_metadata(raw_meta)
    header_meta = {
        "format": "sinter-ssl",
        "schema_version": str(clean_meta.get("schema_version", 1)),
        SAFETENSORS_META_KEY: json.dumps(
            clean_meta, sort_keys=True, separators=(",", ":")
        ),
    }

    tmp_weights = f"{weights_path}.tmp"
    save_file(tensors, tmp_weights, metadata=header_meta)
    os.replace(tmp_weights, weights_path)

    if write_meta_sidecar:
        mpath = meta_path_for_weights(weights_path)
        tmp_meta = f"{mpath}.tmp"
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            json.dump(clean_meta, mf, indent=2, sort_keys=True)
        os.replace(tmp_meta, mpath)

    return weights_path


def save_checkpoint(
    weights_path: str,
    params: Any,
    batch_stats: Any,
    config: Any = None,
    extra_meta: dict[str, Any] | None = None,
    opt_state: Any = None,
    train_state: dict[str, Any] | None = None,
) -> str:
    """Atomically write ``.safetensors`` (weights + embedded header) or ``.pkl`` + ``.meta.json``."""
    if is_safetensors_path(weights_path):
        if opt_state is not None or train_state is not None:
            raise ValueError(
                "Safetensors checkpoints store model weights and metadata only; "
                "use a .pkl path when saving optimizer/training resume state."
            )
        return save_safetensors(
            weights_path,
            params,
            batch_stats,
            config=config,
            extra_meta=extra_meta,
        )

    import jax

    ckpt_dir = os.path.dirname(os.path.abspath(weights_path))
    os.makedirs(ckpt_dir, exist_ok=True)

    payload: dict[str, Any] = {
        "params": jax.device_get(params),
        "batch_stats": jax.device_get(batch_stats),
    }
    if opt_state is not None:
        payload["opt_state"] = jax.device_get(opt_state)
    if train_state is not None:
        payload["train_state"] = jax.device_get(train_state)

    tmp_weights = f"{weights_path}.tmp"
    with open(tmp_weights, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_weights, weights_path)

    if (
        config is not None
        or extra_meta is not None
        or opt_state is not None
        or train_state is not None
    ):
        merged_extra: dict[str, Any] = {
            "has_opt_state": opt_state is not None,
            "has_train_state": train_state is not None,
        }
        if isinstance(train_state, dict) and train_state.get("epoch") is not None:
            merged_extra["epoch"] = int(train_state["epoch"])
        if extra_meta:
            merged_extra.update(extra_meta)
        meta = (
            checkpoint_meta_from_config(config, extra=merged_extra)
            if config is not None
            else merged_extra
        )
        mpath = meta_path_for_weights(weights_path)
        tmp_meta = f"{mpath}.tmp"
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            json.dump(meta, mf, indent=2, sort_keys=True)
        os.replace(tmp_meta, mpath)

    return weights_path


def _parse_safetensors_header_meta(header: Mapping[str, str] | None) -> dict[str, Any] | None:
    if not header:
        return None
    raw = header.get(SAFETENSORS_META_KEY)
    if not raw:
        return None
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else None


def load_checkpoint_metadata(weights_path: str) -> dict[str, Any] | None:
    """Return checkpoint metadata from ``.safetensors`` header or ``.meta.json`` sidecar."""
    local_path = resolve_weights_path(weights_path)

    if is_safetensors_path(local_path):
        from safetensors import safe_open

        if os.path.exists(local_path):
            with safe_open(local_path, framework="numpy") as f:
                meta = _parse_safetensors_header_meta(f.metadata())
            if meta is not None:
                return meta

    candidates = [meta_path_for_weights(local_path)]
    if local_path.endswith(".pkl"):
        candidates.append(local_path[:-4] + ".meta.json")
    elif local_path.endswith(SAFETENSORS_EXT):
        candidates.append(local_path[: -len(SAFETENSORS_EXT)] + ".meta.json")
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as mf:
                return json.load(mf)
    return None


def load_checkpoint(
    weights_path: str,
    *,
    weights_only: bool = False,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Load a ``.safetensors`` or ``.pkl`` checkpoint (local path or ``hf://`` URI) and its metadata."""
    local_path = resolve_weights_path(weights_path)

    if is_safetensors_path(local_path):
        from safetensors import safe_open

        params_flat: dict[str, Any] = {}
        bstats_flat: dict[str, Any] = {}
        unprefixed_flat: dict[str, Any] = {}
        with safe_open(local_path, framework="numpy") as f:
            header_meta = _parse_safetensors_header_meta(f.metadata())
            for k in f.keys():
                if k.startswith("params/"):
                    params_flat[k[len("params/") :]] = f.get_tensor(k)
                elif k.startswith("batch_stats/"):
                    bstats_flat[k[len("batch_stats/") :]] = f.get_tensor(k)
                else:
                    unprefixed_flat[k] = f.get_tensor(k)
        if not params_flat and unprefixed_flat:
            params_flat = unprefixed_flat
        variables: dict[str, Any] = {
            "params": _unflatten_tensor_tree(params_flat),
            "batch_stats": _unflatten_tensor_tree(bstats_flat),
        }
        meta = header_meta if header_meta is not None else load_checkpoint_metadata(local_path)
        return variables, meta

    with open(local_path, "rb") as f:
        variables = pickle.load(f)
    if weights_only and isinstance(variables, dict):
        variables = {
            "params": variables["params"],
            "batch_stats": variables.get("batch_stats", {}),
        }
    meta = load_checkpoint_metadata(local_path)
    return variables, meta


def apply_checkpoint_metadata_to_config(
    config: Any,
    meta: dict[str, Any] | None,
    explicit_overrides: set[str] | None = None,
) -> Any:
    """Populate architecture/structural fields on ``config`` from checkpoint sidecar."""
    if not meta:
        return config
    if "img_size" in meta and meta["img_size"] is not None:
        config._train_img_size = int(meta["img_size"])
    if "pooling" in meta and meta["pooling"] is not None:
        config._train_pooling = str(meta["pooling"])
    skip = explicit_overrides or set()
    for k in METADATA_CONFIG_KEYS:
        if k in meta and meta[k] is not None and k not in skip and hasattr(config, k):
            setattr(config, k, meta[k])
    return config


def _normalize_nested_dicts(node: Any) -> Any:
    from flax.core import FrozenDict

    if isinstance(node, (FrozenDict, dict)):
        return {k: _normalize_nested_dicts(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_normalize_nested_dicts(v) for v in node]
    if isinstance(node, tuple) and hasattr(node, "_fields"):
        return type(node)(*(_normalize_nested_dicts(v) for v in node))
    if isinstance(node, tuple):
        return tuple(_normalize_nested_dicts(v) for v in node)
    return node


def _average_batch_stats_trees(
    bs_list: list[dict[str, Any]], weights: list[float]
) -> dict[str, Any]:
    """Average BatchNorm collections using the exact mixture law of total variance."""
    import numpy as np

    if not bs_list or not bs_list[0]:
        return {}

    def _merge_nodes(nodes: list[Any]) -> Any:
        first = nodes[0]
        if isinstance(first, dict):
            if "mean" in first and "var" in first and not isinstance(first["mean"], dict):
                means = [np.asarray(n["mean"], dtype=np.float64) for n in nodes]
                vars_ = [np.asarray(n["var"], dtype=np.float64) for n in nodes]
                mu_bar = sum(w * m for w, m in zip(weights, means))
                second_moment = sum(
                    w * (v + np.square(m)) for w, m, v in zip(weights, means, vars_)
                )
                var_bar = np.maximum(second_moment - np.square(mu_bar), 0.0)
                out: dict[str, Any] = {}
                for k in first:
                    if k == "mean":
                        out[k] = mu_bar.astype(np.asarray(first["mean"]).dtype)
                    elif k == "var":
                        out[k] = var_bar.astype(np.asarray(first["var"]).dtype)
                    else:
                        out[k] = _merge_nodes([n[k] for n in nodes])
                return out
            return {k: _merge_nodes([n[k] for n in nodes]) for k in first}
        arr0 = np.asarray(first)
        if np.issubdtype(arr0.dtype, np.floating):
            acc = sum(
                w * np.asarray(n, dtype=np.float64) for w, n in zip(weights, nodes)
            )
            return acc.astype(arr0.dtype)
        return arr0.copy()

    return _merge_nodes(bs_list)


def soup_checkpoints(
    checkpoint_paths: list[str] | tuple[str, ...],
    output_path: str | None = None,
    *,
    weights: list[float] | tuple[float, ...] | None = None,
    project_manifold: bool = True,
    kernel_standardization: bool | None = None,
    ws_self_attention: bool | None = None,
    pin_encoder_norm: bool | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Average milestone checkpoints in float64 and re-project onto the WS/LN manifold.

    Merges BatchNorm moments via the exact mixture law of total variance and re-applies
    ``standardize_kernels`` + ``pin_encoder_norm_affine`` on CPU so chord averaging
    across the weight sphere introduces zero norm shrinkage (Section 3.6).
    """
    import jax
    import jax.numpy as jnp
    import numpy as np

    from src.training_utils import pin_encoder_norm_affine, standardize_kernels

    paths = [str(p) for p in checkpoint_paths]
    if not paths:
        raise ValueError("soup_checkpoints requires at least 1 checkpoint path.")

    k_cnt = len(paths)
    if weights is None:
        norm_weights = [1.0 / float(k_cnt)] * k_cnt
    else:
        if len(weights) != k_cnt:
            raise ValueError(
                f"weights length ({len(weights)}) must match checkpoint_paths ({k_cnt})."
            )
        w_f64 = np.asarray(weights, dtype=np.float64)
        if np.any(w_f64 < 0.0) or not np.all(np.isfinite(w_f64)):
            raise ValueError(f"weights must be finite and >= 0, got {weights!r}.")
        w_sum = float(np.sum(w_f64))
        if w_sum <= 0.0:
            raise ValueError(f"sum(weights) must be > 0, got {w_sum}.")
        norm_weights = [float(w / w_sum) for w in w_f64]

    params_list: list[dict[str, Any]] = []
    bs_list: list[dict[str, Any]] = []
    metas: list[dict[str, Any] | None] = []
    ref_treedef = None
    ref_shapes: list[tuple[int, ...]] | None = None

    for p in paths:
        vars_i, meta_i = load_checkpoint(p, weights_only=True)
        p_i = _normalize_nested_dicts(vars_i["params"])
        bs_i = _normalize_nested_dicts(vars_i.get("batch_stats", {}) or {})
        leaves_i, treedef_i = jax.tree_util.tree_flatten(p_i)
        shapes_i = [tuple(np.asarray(x).shape) for x in leaves_i]
        if ref_treedef is None:
            ref_treedef = treedef_i
            ref_shapes = shapes_i
        elif treedef_i != ref_treedef or shapes_i != ref_shapes:
            raise ValueError(
                f"Checkpoint {p!r} parameter pytree/shapes do not match {paths[0]!r}."
            )
        params_list.append(p_i)
        bs_list.append(bs_i)
        metas.append(meta_i)

    def _avg_param_leaf(*leaves: Any) -> np.ndarray:
        arr0 = np.asarray(leaves[0])
        if np.issubdtype(arr0.dtype, np.floating):
            acc = sum(
                w * np.asarray(leaf, dtype=np.float64)
                for w, leaf in zip(norm_weights, leaves)
            )
            return acc.astype(arr0.dtype)
        return arr0.copy()

    soup_params = jax.tree_util.tree_map(_avg_param_leaf, *params_list)
    soup_batch_stats = _average_batch_stats_trees(bs_list, norm_weights)

    meta0 = next((m for m in metas if isinstance(m, dict)), None) or {}
    do_ks = False
    do_ws_sa = False
    do_pin = False
    if project_manifold:
        do_ks = (
            bool(meta0.get("kernel_standardization", True))
            if kernel_standardization is None
            else bool(kernel_standardization)
        )
        do_ws_sa = (
            bool(meta0.get("ws_self_attention", True))
            if ws_self_attention is None
            else bool(ws_self_attention)
        )
        do_pin = (
            bool(meta0.get("pin_encoder_norm_affine", True))
            if pin_encoder_norm is None
            else bool(pin_encoder_norm)
        )
        if do_ks or do_pin:
            cpu_dev = jax.devices("cpu")[0]
            with jax.default_device(cpu_dev):
                p_jnp = jax.tree_util.tree_map(jnp.asarray, soup_params)
                if do_ks:
                    p_jnp = standardize_kernels(p_jnp, ws_self_attention=do_ws_sa)
                if do_pin:
                    p_jnp = pin_encoder_norm_affine(p_jnp)
                soup_params = jax.device_get(p_jnp)

    soup_epochs = [
        int(m["epoch"])
        for m in metas
        if isinstance(m, dict) and m.get("epoch") is not None
    ]
    soup_meta: dict[str, Any] = dict(meta0) if meta0 else {"schema_version": 1}
    if soup_epochs:
        soup_meta["epoch"] = max(soup_epochs)
    soup_meta.update(
        {
            "is_soup": True,
            "soup_sources": paths,
            "soup_weights": norm_weights,
            "soup_epochs": soup_epochs,
            "soup_project_manifold": bool(project_manifold),
            "soup_kernel_standardization": bool(do_ks),
            "soup_ws_self_attention": bool(do_ws_sa),
            "soup_pin_encoder_norm": bool(do_pin),
            "has_opt_state": False,
            "has_train_state": False,
        }
    )
    if extra_meta:
        soup_meta.update(extra_meta)

    if output_path is not None:
        save_checkpoint(
            output_path,
            soup_params,
            soup_batch_stats,
            extra_meta=soup_meta,
        )

    return {"params": soup_params, "batch_stats": soup_batch_stats}, soup_meta
