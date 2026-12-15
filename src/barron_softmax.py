# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Numerically stable Softmax, Log-Softmax, Cross-Entropy, and Dot-Product Attention.

Implements the floating-point fixes from Jonathan T. Barron,
"A Fix for Softmax and Cross-Entropy" (arXiv:2610.31642, https://arxiv.org/abs/2610.31642):

1. **Softmax Collapse fix** (`barron_log_softmax`, `barron_softmax`, `barron_cross_entropy`):
   Standard implementations evaluate `log(1 + sum_{j != i*} exp(z_j - z_{i*}))` via
   `log(sum_j exp(z_j - z_max))`, explicitly adding `1.0` (from `exp(0)`) to `s`.
   Once the top margin exceeds `c_d` (`~5.5` in bfloat16, `~16.6` in float32),
   `1.0 + s` rounds to `1.0`, collapsing the winning log-probability and target
   gradient to exact `0.0` while non-target gradients remain non-zero (`sum_k g_k != 0`).
   Under unregularized Adam (`weight_decay = 0`), second-moment decay above `c_d`
   triggers destructive "slingshot" spikes. Removing the `i_max` / target entry from
   the sum and using `log1p` / `expm1` preserves exact relative precision and zero-sum
   gradients all the way to exponent underflow (`m ~ 88`).

2. **Softmax Cancellation fix** (`barron_soft_target_cross_entropy`):
   Standard soft-target cross-entropy `-sum_k softmax(z_T)_k * log_softmax(z_S)_k`
   subtracts rounded probabilities in backward (`q - p`), leaving non-zero residual
   gradients even when `z_S == z_T`. Using a centered `expm1` / `log1p` formulation
   with a custom stop-gradient pass yields exact zero gradient at `z_S == z_T` and
   smooth Taylor behavior for `|s| < 1`, with overflow-safe guards for extreme logits.
"""

from __future__ import annotations

import functools
from typing import Any, Callable

import jax
import jax.numpy as jnp
from flax.linen.dtypes import promote_dtype


def _acc_dtype(dtype: Any, upcast_low_precision: bool = True) -> Any:
    """Use float32 accumulation for reduced-precision inputs when requested; preserve fp32/fp64."""
    dt = jnp.dtype(dtype)
    if upcast_low_precision and dt in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16)):
        return jnp.float32
    return dt


def barron_log_softmax(
    z: jax.Array, axis: int = -1, *, upcast_low_precision: bool = True
) -> jax.Array:
    """Barron (2610.31642) log-softmax avoiding `1 + exp(-m)` Softmax Collapse.

    Safe on partially or fully `-inf` masked rows and preserves `z.dtype`.
    When `upcast_low_precision=False`, executes natively in `z.dtype` (e.g. `bfloat16`),
    still avoiding Softmax Collapse via `log1p`.
    """
    ndim = z.ndim
    ax = axis if axis >= 0 else ndim + axis
    acc_dt = _acc_dtype(z.dtype, upcast_low_precision=upcast_low_precision)
    zf = z.astype(acc_dt)

    i_max = jnp.argmax(zf, axis=ax)
    z_max = jnp.take_along_axis(zf, jnp.expand_dims(i_max, axis=ax), axis=ax)
    max_finite = jnp.isfinite(z_max)
    z_max_safe = jnp.where(max_finite, z_max, jnp.zeros_like(z_max))

    is_max = jax.nn.one_hot(i_max, zf.shape[ax], dtype=bool, axis=ax) & max_finite
    zero = jnp.zeros((), dtype=acc_dt)
    shifted = jnp.where(is_max, zero, zf - z_max_safe)
    exp_others = jnp.where(is_max, zero, jnp.exp(shifted))
    s = jnp.sum(exp_others, axis=ax, keepdims=True)
    out = shifted - jnp.log1p(s)
    return out.astype(z.dtype)


def barron_softmax(
    z: jax.Array, axis: int = -1, *, upcast_low_precision: bool = True
) -> jax.Array:
    """Barron (2610.31642) softmax: `exp(barron_log_softmax(z, axis=axis))`."""
    acc_dt = _acc_dtype(z.dtype, upcast_low_precision=upcast_low_precision)
    log_p = barron_log_softmax(
        z.astype(acc_dt), axis=axis, upcast_low_precision=upcast_low_precision
    )
    return jnp.exp(log_p).astype(z.dtype)


def barron_cross_entropy(
    z: jax.Array, labels: jax.Array, *, upcast_low_precision: bool = True
) -> jax.Array:
    """Barron (2610.31642) integer-label cross-entropy along `axis=-1`.

    Computes `-log softmax(z)[labels]` via:
        b + log1p(sum_{j != t} exp(z_j - z_t - b) + expm1(-b))
    where `b = max(0, max_{j != t} (z_j - z_t)) >= 0`.
    Returns per-example losses in `float32` (or `z.dtype` when `upcast_low_precision=False`).
    """
    acc_dt = _acc_dtype(z.dtype, upcast_low_precision=upcast_low_precision)
    zf = z.astype(acc_dt)
    labels_i = labels.astype(jnp.int32)

    z_t = jnp.take_along_axis(zf, labels_i[..., None], axis=-1)
    zt_finite = jnp.isfinite(z_t)
    z_t_safe = jnp.where(zt_finite, z_t, jnp.zeros_like(z_t))
    is_t = jax.nn.one_hot(labels_i, zf.shape[-1], dtype=bool)
    zero = jnp.zeros((), dtype=acc_dt)

    shifted = jnp.where(is_t, zero, zf - z_t_safe)
    b = jnp.max(shifted, axis=-1, keepdims=True)
    b_safe = jnp.where(jnp.isfinite(b), b, jnp.zeros_like(b))
    s = jnp.sum(jnp.where(is_t, zero, jnp.exp(shifted - b_safe)), axis=-1)
    b0 = b_safe[..., 0]
    loss = b0 + jnp.log1p(s + jnp.expm1(-b0))
    return jnp.where(zt_finite[..., 0], loss, jnp.full_like(loss, jnp.inf))


def barron_soft_target_cross_entropy(
    z_student: jax.Array,
    z_teacher: jax.Array,
    *,
    upcast_low_precision: bool = True,
) -> jax.Array:
    """Barron (2610.31642) soft-target cross-entropy `H(softmax(z_T), softmax(z_S))`.

    Eliminates Softmax Cancellation in the gradient `q - p` when `z_S -> z_T`,
    returning exact zero gradient when `z_S == z_T` and overflow/mask-safe values
    and gradients across arbitrary logit scales (including `-inf` masked entries).
    `z_teacher` is treated as a stop-gradient target.
    """
    dt_s = _acc_dtype(z_student.dtype, upcast_low_precision=upcast_low_precision)
    dt_t = _acc_dtype(z_teacher.dtype, upcast_low_precision=upcast_low_precision)
    acc_dt = jnp.result_type(dt_s, dt_t)

    z_s = z_student.astype(acc_dt)
    z_t = jax.lax.stop_gradient(z_teacher.astype(acc_dt))

    log_q = barron_log_softmax(z_s, axis=-1, upcast_low_precision=upcast_low_precision)
    log_p = barron_log_softmax(z_t, axis=-1, upcast_low_precision=upcast_low_precision)
    q = jnp.exp(log_q)
    p = jnp.exp(log_p)

    # Sanitize non-finite entries BEFORE subtraction so (-inf) - (-inf) never produces NaN
    # in either forward evaluation or JAX reverse-mode autodiff.
    s_finite = jnp.isfinite(z_s)
    t_support = jnp.isfinite(z_t) & (p > 0)
    z_s_safe = jnp.where(s_finite, z_s, jnp.zeros_like(z_s))
    z_t_safe = jnp.where(t_support, z_t, jnp.zeros_like(z_t))
    active = s_finite & t_support

    delta = jnp.where(active, z_s_safe - z_t_safe, jnp.zeros_like(z_s))
    d = delta - jnp.sum(p * delta, axis=-1, keepdims=True)
    d_supp = jnp.where(active, d, jnp.zeros_like(d))

    # When max |d| < 20, expm1(d) cannot overflow fp32 and Barron's exact formula
    # applies; for huge logit discrepancies (max |d| >= 20), log_q - log_p is far
    # outside |s| < 1 and avoids expm1 overflow in the unselected where branch.
    all_support_student_finite = jnp.all(~t_support | s_finite, axis=-1, keepdims=True)
    near = all_support_student_finite & (
        jnp.max(jnp.abs(d_supp), axis=-1, keepdims=True) < 20.0
    )
    d_clipped = jnp.clip(d_supp, -20.0, 20.0)
    s_near = d_supp - jnp.log1p(
        jnp.sum(
            jnp.where(active, p * jnp.expm1(d_clipped), jnp.zeros_like(z_s)),
            axis=-1,
            keepdims=True,
        )
    )
    s_far = jnp.where(
        active,
        jnp.where(s_finite, log_q, jnp.zeros_like(log_q))
        - jnp.where(t_support, log_p, jnp.zeros_like(log_p)),
        jnp.full_like(z_s, jnp.inf),
    )
    s = jnp.where(near, s_near, s_far)

    use_taylor = active & (jnp.abs(s) < 1.0)
    s_safe = jnp.clip(jnp.where(use_taylor, s, jnp.zeros_like(s)), -1.0, 1.0)
    u = jnp.where(use_taylor, p * jnp.expm1(s_safe), q - p)
    g = u - q * jnp.sum(u, axis=-1, keepdims=True)

    sg = jax.lax.stop_gradient
    safe_log_q = jnp.where(p > 0, sg(log_q), jnp.zeros_like(log_q))
    loss = -jnp.sum(p * safe_log_q, axis=-1)
    # Use z_s_safe in zero-valued straight-through surrogate so (-inf) - (-inf) cannot yield NaN.
    surrogate = jnp.sum(sg(g) * (z_s_safe - sg(z_s_safe)), axis=-1)
    return loss + surrogate


def barron_dot_product_attention_weights(
    query: jax.Array,
    key: jax.Array,
    bias: jax.Array | None = None,
    mask: jax.Array | None = None,
    broadcast_dropout: bool = True,
    dropout_rng: jax.Array | None = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
    dtype: Any = None,
    precision: Any = None,
    module: Any = None,
    force_fp32_for_softmax: bool = True,
    einsum_dot_general: Callable[..., jax.Array] | None = None,
    einsum: Callable[..., jax.Array] | None = None,
) -> jax.Array:
    """Drop-in replacement for `flax.linen.dot_product_attention_weights` using `barron_softmax`."""
    if (precision or einsum_dot_general) and einsum:
        raise ValueError(
            "precision/einsum_dot_general and einsum are mutually exclusive."
        )
    if not einsum:
        einsum = functools.partial(
            jnp.einsum,
            precision=precision,
            _dot_general=einsum_dot_general
            if einsum_dot_general
            else jax.lax.dot_general,
        )

    query, key = promote_dtype(query, key, dtype=dtype)
    dtype = query.dtype

    depth = query.shape[-1]
    query = query / jnp.sqrt(depth).astype(dtype)
    attn_weights = einsum("...qhd,...khd->...hqk", query, key)

    if bias is not None:
        attn_weights = attn_weights + bias
    upcast_fp32 = force_fp32_for_softmax and jnp.dtype(dtype) in (
        jnp.dtype(jnp.bfloat16),
        jnp.dtype(jnp.float16),
    )
    if mask is not None:
        softmax_dt = jnp.float32 if upcast_fp32 else dtype
        big_neg = jnp.finfo(softmax_dt).min
        attn_weights = jnp.where(
            mask,
            attn_weights.astype(softmax_dt),
            big_neg,
        )

    if upcast_fp32 and attn_weights.dtype != jnp.float32:
        attn_weights = barron_softmax(
            attn_weights.astype(jnp.float32), axis=-1, upcast_low_precision=True
        ).astype(dtype)
    else:
        attn_weights = barron_softmax(
            attn_weights, axis=-1, upcast_low_precision=upcast_fp32
        ).astype(dtype)

    if module:
        module.sow("intermediates", "attention_weights", attn_weights)

    if not deterministic and dropout_rate > 0.0:
        keep_prob = 1.0 - dropout_rate
        if broadcast_dropout:
            dropout_shape = tuple([1] * (key.ndim - 2)) + attn_weights.shape[-2:]
            keep = jax.random.bernoulli(dropout_rng, keep_prob, dropout_shape)
        else:
            keep = jax.random.bernoulli(dropout_rng, keep_prob, attn_weights.shape)
        multiplier = keep.astype(dtype) / jnp.asarray(keep_prob, dtype=dtype)
        attn_weights = attn_weights * multiplier

    return attn_weights


def barron_dot_product_attention(
    query: jax.Array,
    key: jax.Array,
    value: jax.Array,
    bias: jax.Array | None = None,
    mask: jax.Array | None = None,
    broadcast_dropout: bool = True,
    dropout_rng: jax.Array | None = None,
    dropout_rate: float = 0.0,
    deterministic: bool = False,
    dtype: Any = None,
    precision: Any = None,
    module: Any = None,
    force_fp32_for_softmax: bool = True,
    einsum_dot_general: Callable[..., jax.Array] | None = None,
    qk_attn_weights_einsum: Callable[..., jax.Array] | None = None,
    attn_weights_value_einsum: Callable[..., jax.Array] | None = None,
) -> jax.Array:
    """Drop-in `attention_fn` for `flax.linen.SelfAttention` using Barron softmax."""
    if (qk_attn_weights_einsum and not attn_weights_value_einsum) or (
        not qk_attn_weights_einsum and attn_weights_value_einsum
    ):
        raise ValueError(
            "qk_attn_weights_einsum and attn_weights_value_einsum must be specified together."
        )
    if (precision or einsum_dot_general) and (
        qk_attn_weights_einsum or attn_weights_value_einsum
    ):
        raise ValueError(
            "precision/einsum_dot_general and custom einsums are mutually exclusive."
        )

    query, key, value = promote_dtype(query, key, value, dtype=dtype)
    dtype = query.dtype

    attn_weights = barron_dot_product_attention_weights(
        query,
        key,
        bias=bias,
        mask=mask,
        broadcast_dropout=broadcast_dropout,
        dropout_rng=dropout_rng,
        dropout_rate=dropout_rate,
        deterministic=deterministic,
        dtype=dtype,
        precision=precision,
        module=module,
        force_fp32_for_softmax=force_fp32_for_softmax,
        einsum_dot_general=einsum_dot_general,
        einsum=qk_attn_weights_einsum,
    )
    if not attn_weights_value_einsum:
        attn_weights_value_einsum = functools.partial(
            jnp.einsum,
            precision=precision,
            _dot_general=einsum_dot_general
            if einsum_dot_general
            else jax.lax.dot_general,
        )
    return attn_weights_value_einsum("...hqk,...khd->...qhd", attn_weights, value)
