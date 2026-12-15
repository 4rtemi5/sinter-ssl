# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Zero-weight-decay spherical gauge pinning, decoupled gradient clipping, and optimizer guards."""

from __future__ import annotations

import math
from functools import partial

import jax
import jax.numpy as jnp
import optax
from flax.traverse_util import flatten_dict, unflatten_dict

PROBE_PARAM_ROOTS = ("head_linear", "centroids")


def is_probe_param_path(path) -> bool:
    """Return True if ``path`` belongs to the detached online monitoring probe."""
    if not path:
        return False
    first = getattr(path[0], "key", None)
    if str(first) == "params" and len(path) > 1:
        first = getattr(path[1], "key", None)
    return str(first) in PROBE_PARAM_ROOTS


def _is_floating_leaf(leaf) -> bool:
    if getattr(leaf, "dtype", None) == jax.dtypes.float0:
        return False
    arr = jnp.asarray(leaf)
    return arr.size > 0 and jnp.issubdtype(arr.dtype, jnp.floating)


def ssl_and_probe_global_norms(updates) -> tuple[jax.Array, jax.Array]:
    """Return ``(ssl_norm, probe_norm)`` L2 global norms across SSL vs detached-probe leaves."""
    ssl_sq = jnp.zeros((), dtype=jnp.float32)
    probe_sq = jnp.zeros((), dtype=jnp.float32)
    for path, leaf in jax.tree_util.tree_leaves_with_path(updates):
        if not _is_floating_leaf(leaf):
            continue
        arr = jnp.asarray(leaf, dtype=jnp.float32)
        sq = jnp.sum(jnp.square(arr))
        if is_probe_param_path(path):
            probe_sq = probe_sq + sq
        else:
            ssl_sq = ssl_sq + sq
    return jnp.sqrt(ssl_sq), jnp.sqrt(probe_sq)


def clip_ssl_and_probe_by_global_norm(
    probe_max_norm: float,
    ssl_max_norm: float,
) -> optax.GradientTransformation:
    """Independently clip detached online-probe and SSL backbone/head global L2 norms.

    Uses stateless ``optax.EmptyState()`` so checkpoints saved with ``optax.clip_by_global_norm``
    retain bit-compatible ``opt_state`` pytrees when resumed via ``--resume_from``.
    """
    p_max = float(probe_max_norm)
    s_max = float(ssl_max_norm)
    if (
        not math.isfinite(p_max)
        or not math.isfinite(s_max)
        or p_max < 0.0
        or s_max < 0.0
    ):
        raise ValueError(
            f"probe_max_norm and ssl_max_norm must be finite and >= 0, got {(p_max, s_max)}."
        )

    def init_fn(params):
        del params
        return optax.EmptyState()

    def update_fn(updates, state, params=None):
        del params
        ssl_norm, probe_norm = ssl_and_probe_global_norms(updates)
        p_trigger = (probe_norm > p_max) & (p_max > 0.0)
        s_trigger = (ssl_norm > s_max) & (s_max > 0.0)
        p_scale = jnp.asarray(p_max, dtype=jnp.float32) / jnp.maximum(
            probe_norm, 1e-12
        )
        s_scale = jnp.asarray(s_max, dtype=jnp.float32) / jnp.maximum(
            ssl_norm, 1e-12
        )

        def _scale_leaf(path, g):
            if not _is_floating_leaf(g):
                return g
            if is_probe_param_path(path):
                scaled = (g.astype(jnp.float32) * p_scale).astype(g.dtype)
                return jnp.where(p_trigger, scaled, g)
            scaled = (g.astype(jnp.float32) * s_scale).astype(g.dtype)
            return jnp.where(s_trigger, scaled, g)

        return jax.tree_util.tree_map_with_path(_scale_leaf, updates), state

    return optax.GradientTransformation(init_fn, update_fn)


def _clip_leaf_rms(u: jax.Array, max_rms: float) -> jax.Array:
    if not _is_floating_leaf(u):
        return u
    uf = u.astype(jnp.float32)
    rms = jnp.sqrt(jnp.mean(jnp.square(uf)))
    m_rms = jnp.asarray(max_rms, dtype=jnp.float32)
    trigger = rms > m_rms
    scaled = (uf * (m_rms / jnp.maximum(rms, 1e-12))).astype(u.dtype)
    return jnp.where(trigger, scaled, u)


def adam_with_update_rms_clip(
    learning_rate,
    max_update_rms: float = 0.50,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> optax.GradientTransformation:
    """Adam with Adafactor-style per-leaf RMS cap on ``m_hat / (sqrt(v_hat) + eps)``.

    Preserves the exact 2-tuple ``(ScaleByAdamState, ScaleByScheduleState)`` state
    structure of ``optax.adam(learning_rate=...)`` for seamless ``opt_state`` resume.
    """
    m_rms = float(max_update_rms)
    if not math.isfinite(m_rms) or m_rms < 0.0:
        raise ValueError(f"max_update_rms must be finite and >= 0, got {m_rms}.")
    adam_part = optax.scale_by_adam(b1=b1, b2=b2, eps=eps)
    sched_part = optax.scale_by_learning_rate(learning_rate)

    def init_fn(params):
        return (adam_part.init(params), sched_part.init(params))

    def update_fn(updates, state, params=None):
        adam_state, sched_state = state
        u, new_adam_state = adam_part.update(updates, adam_state, params)
        if m_rms > 0.0:
            u = jax.tree_util.tree_map(lambda leaf: _clip_leaf_rms(leaf, m_rms), u)
        u, new_sched_state = sched_part.update(u, sched_state, params)
        return u, (new_adam_state, new_sched_state)

    return optax.GradientTransformation(init_fn, update_fn)


@jax.tree_util.register_pytree_node_class
class LossScale:
    """Dynamic loss scaling for optional float16 mixed-precision training."""

    def __init__(self, scale=None, counter=None, is_on=True, growth_interval=2000):
        self.scale = jnp.array(2.0**15, dtype=jnp.float32) if scale is None else scale
        self.counter = jnp.array(0, dtype=jnp.int32) if counter is None else counter
        self.is_on = is_on
        self.growth_interval = growth_interval

    def tree_flatten(self):
        return (self.scale, self.counter), (self.is_on, self.growth_interval)

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        is_on, growth_interval = aux_data
        scale, counter = children
        return cls(
            scale=scale, counter=counter, is_on=is_on, growth_interval=growth_interval
        )

    def scale_loss(self, loss):
        return loss * self.scale if self.is_on else loss

    def unscale_grads(self, grads):
        if not self.is_on:
            return grads
        inv_scale = 1.0 / self.scale
        return jax.tree.map(lambda g: g * inv_scale, grads)

    def unscale_loss(self, loss):
        return loss / self.scale if self.is_on else loss

    def update(self, is_valid_step):
        if not self.is_on:
            return self

        def grow_scale(op):
            s, _ = op
            new_s = jnp.clip(
                s * 2.0, max=jnp.finfo(jnp.float16).max.astype(jnp.float32)
            )
            return new_s, jnp.array(0, dtype=jnp.int32)

        def stay_same(op):
            s, c = op
            return s, c + 1

        def shrink_scale(op):
            s, _ = op
            return jnp.maximum(s / 2.0, 1.0), jnp.array(0, dtype=jnp.int32)

        new_scale, new_counter = jax.lax.cond(
            is_valid_step > 0,
            lambda op: jax.lax.cond(
                op[1] + 1 >= self.growth_interval, grow_scale, stay_same, op
            ),
            shrink_scale,
            (self.scale, self.counter),
        )
        return LossScale(new_scale, new_counter, self.is_on, self.growth_interval)


def apply_weight_standardization(path, leaf, ws_self_attention: bool = True):
    """Project fan-in kernels onto the zero-mean sphere of radius sqrt(2).

    Skips the detached online monitoring probe ``head_linear``. When
    ``ws_self_attention=True``, standardizes per-head SelfAttention kernels along
    their exact fan-in axes (``axis=(0,)`` for Q/K/V, ``axes=(0, 1)`` for out).
    """
    keys = [str(getattr(p, "key", "")) for p in path]
    if any(k == "head_linear" for k in keys):
        return leaf
    if any("SelfAttention" in k for k in keys):
        if not ws_self_attention:
            return leaf
        if path and path[-1].key == "kernel" and len(keys) >= 2 and leaf.ndim == 3:
            proj_name = keys[-2]
            if proj_name in ("query", "key", "value"):
                axes = (0,)
            elif proj_name == "out":
                axes = (0, 1)
            else:
                return leaf
            leaf = leaf - jnp.mean(leaf, axis=axes, keepdims=True)
            norm = jnp.sqrt(jnp.sum(jnp.square(leaf), axis=axes, keepdims=True))
            leaf = leaf / jnp.maximum(norm, 1e-8)
            return leaf * jnp.sqrt(2.0)
        return leaf
    if path and path[-1].key == "kernel" and leaf.ndim > 1:
        axes = tuple(range(leaf.ndim - 1))
        leaf = leaf - jnp.mean(leaf, axis=axes, keepdims=True)
        norm = jnp.sqrt(jnp.sum(jnp.square(leaf), axis=axes, keepdims=True))
        leaf = leaf / jnp.maximum(norm, 1e-8)
        return leaf * jnp.sqrt(2.0)
    return leaf


@partial(jax.jit, static_argnames=("ws_self_attention",))
def standardize_kernels(params, ws_self_attention: bool = True):
    """Zero-mean / L2-normalize every fan-in kernel leaf, then scale by sqrt(2)."""
    return jax.tree_util.tree_map_with_path(
        partial(apply_weight_standardization, ws_self_attention=ws_self_attention),
        params,
    )


def apply_encoder_norm_pin(path, leaf):
    """Pin ``encoder_norm``, ``cls_norm``, and ``roi_pred_ln`` to ``||gamma||_2 = sqrt(D)``, ``beta = 0``."""
    keys = [str(getattr(p, "key", "")) for p in path]
    if len(keys) >= 2 and keys[-2] in ("encoder_norm", "cls_norm", "roi_pred_ln"):
        if keys[-1] == "scale":
            dim = leaf.size
            target = jnp.sqrt(jnp.asarray(dim, dtype=jnp.float32))
            norm = jnp.linalg.norm(leaf.astype(jnp.float32))
            return leaf * (target / jnp.maximum(norm, 1e-8))
        if keys[-1] == "bias":
            return jnp.zeros_like(leaf)
    return leaf


@jax.jit
def pin_encoder_norm_affine(params):
    """Close the zero-weight-decay LayerNorm-to-BatchNorm affine gauge."""
    return jax.tree_util.tree_map_with_path(apply_encoder_norm_pin, params)


def create_weight_decay_mask(params, debug: bool = False):
    """PyTree mask for optional ``optax.add_decayed_weights`` (True for multi-dim kernels)."""
    flat_params = flatten_dict(params)
    flat_mask = {}
    for path, param in flat_params.items():
        if not hasattr(param, "ndim"):
            flat_mask[path] = False
            continue
        if param.ndim < 2:
            flat_mask[path] = False
        elif path[-1] in ("centroids", "log_temperature", "cls_token"):
            flat_mask[path] = False
        else:
            flat_mask[path] = True
        if debug and flat_mask[path] and hasattr(param, "shape"):
            print(f"Decaying {path} with shape {param.shape}")
    return unflatten_dict(flat_mask)
