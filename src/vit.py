# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Sinter-SSL Vision Transformer with directional [CLS], isolated LayerNorms, certainty pooling, and tangent RoI."""

from __future__ import annotations

from typing import Optional

import flax.linen as nn
import jax
import jax.numpy as jnp

from src.barron_softmax import barron_dot_product_attention


def create_2d_sincos_pos_embed(
    h: int, w: int, dim: int, base_grid_size: Optional[int] = None
) -> jax.Array:
    """2D sin-cos positional embedding on scale-normalized continuous grid coordinates."""
    if base_grid_size is not None and (h != base_grid_size or w != base_grid_size):
        hi = float(max(base_grid_size - 1, 0))
        ys = jnp.array([0.5 * hi]) if h == 1 else jnp.linspace(0.0, hi, h)
        xs = jnp.array([0.5 * hi]) if w == 1 else jnp.linspace(0.0, hi, w)
        y, x = jnp.meshgrid(ys, xs, indexing="ij")
    else:
        y, x = jnp.mgrid[:h, :w]
    omega = jnp.arange(dim // 4) / (dim // 4 - 1)
    omega = 1.0 / (10000**omega)

    y = y.flatten()[:, None] * omega[None, :]
    x = x.flatten()[:, None] * omega[None, :]

    return jnp.concatenate([jnp.sin(y), jnp.cos(y), jnp.sin(x), jnp.cos(x)], axis=1)


class MlpBlock(nn.Module):
    mlp_dim: int
    dtype: str = "float32"
    out_dim: Optional[int] = None

    @nn.compact
    def __call__(self, inputs):
        actual_out_dim = inputs.shape[-1] if self.out_dim is None else self.out_dim
        x = nn.Dense(
            self.mlp_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.truncated_normal(stddev=0.02),
        )(inputs)
        x = nn.gelu(x)
        return nn.Dense(
            actual_out_dim,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            kernel_init=nn.initializers.truncated_normal(stddev=0.02),
        )(x)


class Encoder1DBlock(nn.Module):
    mlp_dim: int
    num_heads: int
    dtype: str = "float32"
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    drop_path_rate: float = 0.0
    layer_scale_init_value: float = 1e-4
    attn_softmax_mode: str = "barron"

    @nn.compact
    def __call__(self, inputs, train: bool, attn_mask=None, drop_path_scale=None):
        hidden_size = inputs.shape[-1]
        gamma_1 = self.param(
            "gamma_1",
            nn.initializers.constant(self.layer_scale_init_value),
            (hidden_size,),
            jnp.float32,
        )
        gamma_2 = self.param(
            "gamma_2",
            nn.initializers.constant(self.layer_scale_init_value),
            (hidden_size,),
            jnp.float32,
        )

        # Self-attention with QK-LayerNorm and collapse-free Barron softmax
        x = nn.LayerNorm(dtype=self.dtype)(inputs)
        if self.attn_softmax_mode == "barron":
            attn_fn = barron_dot_product_attention
        elif self.attn_softmax_mode == "standard":
            attn_fn = nn.dot_product_attention
        else:
            raise ValueError(
                f"attn_softmax_mode={self.attn_softmax_mode!r} not in ('barron', 'standard')."
            )
        x = nn.SelfAttention(
            num_heads=self.num_heads,
            dtype=self.dtype,
            param_dtype=jnp.float32,
            dropout_rate=self.attention_dropout_rate,
            deterministic=not train,
            normalize_qk=True,
            attention_fn=attn_fn,
        )(x, mask=attn_mask)
        x = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(x)
        x = x * gamma_1

        if train and self.drop_path_rate > 0.0:
            eff_dpr = (
                self.drop_path_rate
                if drop_path_scale is None
                else jnp.clip(
                    jnp.asarray(drop_path_scale, dtype=jnp.float32)
                    * float(self.drop_path_rate),
                    0.0,
                    0.999,
                )
            )
            keep_prob = 1.0 - eff_dpr
            b_shape = (x.shape[0],) + (1,) * (x.ndim - 1)
            rng = self.make_rng("dropout")
            binary_tensor = jnp.floor(keep_prob + jax.random.uniform(rng, b_shape))
            x = (x / keep_prob) * binary_tensor

        x = x + inputs

        # Feed-forward block
        y = nn.LayerNorm(dtype=self.dtype)(x)
        y = MlpBlock(mlp_dim=self.mlp_dim, dtype=self.dtype)(y)
        y = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(y)
        y = y * gamma_2

        if train and self.drop_path_rate > 0.0:
            keep_prob = 1.0 - eff_dpr
            b_shape = (y.shape[0],) + (1,) * (y.ndim - 1)
            rng = self.make_rng("dropout")
            binary_tensor = jnp.floor(keep_prob + jax.random.uniform(rng, b_shape))
            y = (y / keep_prob) * binary_tensor

        return x + y


class Encoder(nn.Module):
    num_layers: int
    mlp_dim: int
    num_heads: int
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    drop_path_rate: float = 0.0
    use_remat: bool = True
    dtype: str = "float32"
    return_prenorm: bool = False
    attn_softmax_mode: str = "barron"
    has_cls_token: bool = True
    cls_mask_patch_queries: bool = True

    @nn.compact
    def __call__(
        self,
        inputs,
        train: bool,
        return_last_n: int = 1,
        drop_path_scale=None,
    ):
        x = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(inputs)

        # One-way directional attention mask: [CLS] (q=0) attends to all tokens;
        # spatial patch queries (q>0) attend strictly to spatial patches (k>0).
        dir_cls_mask = None
        if bool(self.has_cls_token and self.cls_mask_patch_queries):
            seq_len = inputs.shape[1]
            q_idx = jnp.arange(seq_len)[:, None]
            k_idx = jnp.arange(seq_len)[None, :]
            dir_cls_mask = ((q_idx == 0) | (k_idx > 0))[None, None, :, :]

        block_cls = (
            nn.remat(Encoder1DBlock, static_argnums=(2,))
            if self.use_remat
            else Encoder1DBlock
        )
        n_keep = int(return_last_n)
        keep_from = max(0, self.num_layers - n_keep) if n_keep > 1 else self.num_layers
        collected_pre = []
        for lyr in range(self.num_layers):
            dpr = self.drop_path_rate * lyr / max(1, self.num_layers - 1)
            x = block_cls(
                mlp_dim=self.mlp_dim,
                num_heads=self.num_heads,
                dropout_rate=self.dropout_rate,
                attention_dropout_rate=self.attention_dropout_rate,
                drop_path_rate=dpr,
                dtype=self.dtype,
                attn_softmax_mode=self.attn_softmax_mode,
                name=f"encoderblock_{lyr}",
            )(x, train, dir_cls_mask, drop_path_scale)
            if n_keep > 1 and lyr >= keep_from:
                collected_pre.append(x)

        enc_norm = nn.LayerNorm(name="encoder_norm", dtype=self.dtype)
        if self.has_cls_token:
            cls_norm = nn.LayerNorm(name="cls_norm", dtype=self.dtype)

            def _norm_seq(h):
                return jnp.concatenate(
                    [cls_norm(h[:, :1, :]), enc_norm(h[:, 1:, :])], axis=1
                )

            if n_keep > 1:
                normed_list = [_norm_seq(h) for h in collected_pre]
                if self.return_prenorm:
                    return normed_list, collected_pre
                return normed_list
            encoded = _norm_seq(x)
            if self.return_prenorm:
                return encoded, x
            return encoded

        if n_keep > 1:
            normed_list = [enc_norm(h) for h in collected_pre]
            if self.return_prenorm:
                return normed_list, collected_pre
            return normed_list
        encoded = enc_norm(x)
        if self.return_prenorm:
            return encoded, x
        return encoded


class VisionTransformer(nn.Module):
    patch_size: int
    hidden_size: int
    num_layers: int
    mlp_dim: int
    num_heads: int
    num_classes: Optional[int] = None
    out_dims: Optional[int] = None
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    drop_path_rate: float = 0.0
    use_mlp_head: bool = True
    use_remat: bool = True
    # Evaluation-only helper: when True, applies mlp_head_* per spatial token (B, T, D)
    # without altering parameter shapes (used by eval_dense_localization.py).
    token_head: bool = False
    dtype: str = "float32"
    pooling: str = "certainty"
    probe_pooling: Optional[str] = None
    pos_embed_base_grid: Optional[int] = None
    attn_softmax_mode: str = "barron"
    mlp_head_hidden_dim: int = 2048
    use_cls_token: bool = True
    cls_head: bool = True
    cls_mask_patch_queries: bool = True
    roi_head: bool = True

    @nn.compact
    def encode_tokens(
        self,
        x,
        train: bool = True,
        return_last_n: int = 1,
        drop_path_scale=None,
        return_prenorm: bool = False,
    ):
        """Patch embedding + scale-normalized 2D sin-cos pos-embed + Transformer encoder."""
        x = nn.Conv(
            features=self.hidden_size,
            kernel_size=(self.patch_size, self.patch_size),
            strides=(self.patch_size, self.patch_size),
            padding="VALID",
            name="embedding",
            dtype=self.dtype,
            param_dtype=jnp.float32,
        )(x)

        b, h, w, c = x.shape
        x = jnp.reshape(x, (b, h * w, c))

        pos_embedding = create_2d_sincos_pos_embed(
            h, w, self.hidden_size, base_grid_size=self.pos_embed_base_grid
        )
        pos_embedding = jax.lax.stop_gradient(pos_embedding)
        x = x + pos_embedding[None, :, :]

        if self.use_cls_token:
            cls_token = self.param(
                "cls_token",
                nn.initializers.normal(0.02),
                (1, 1, self.hidden_size),
                jnp.float32,
            )
            cls_tok = jnp.broadcast_to(cls_token.astype(x.dtype), (b, 1, c))
            x = jnp.concatenate([cls_tok, x], axis=1)

        enc_out = Encoder(
            num_layers=self.num_layers,
            mlp_dim=self.mlp_dim,
            num_heads=self.num_heads,
            dropout_rate=self.dropout_rate,
            attention_dropout_rate=self.attention_dropout_rate,
            drop_path_rate=self.drop_path_rate,
            use_remat=self.use_remat,
            dtype=self.dtype,
            return_prenorm=return_prenorm,
            attn_softmax_mode=self.attn_softmax_mode,
            has_cls_token=self.use_cls_token,
            cls_mask_patch_queries=bool(
                self.use_cls_token and self.cls_mask_patch_queries
            ),
            name="Transformer",
        )(
            x,
            train=train,
            return_last_n=return_last_n,
            drop_path_scale=drop_path_scale,
        )
        if int(return_last_n) > 1:
            if return_prenorm:
                return enc_out
            return enc_out, [None] * len(enc_out)
        if return_prenorm:
            return enc_out
        return enc_out, None

    @nn.compact
    def pool_tokens(self, x, x_prenorm=None, pooling=None):
        """Parameter-free certainty token pooling ``z_t / (1 + z_t)`` and evaluation readouts."""
        del x_prenorm
        pooling = self.pooling if pooling is None else pooling
        valid_pooling = (
            "mean",
            "certainty",
            "certainty_mean",
            "dual",
            "cls",
            "cls_certainty",
            "cls_dual",
        )
        if pooling not in valid_pooling:
            raise ValueError(f"pooling={pooling!r} not in {valid_pooling}.")
        is_cls_pool = pooling in ("cls", "cls_certainty", "cls_dual")
        if is_cls_pool and not self.use_cls_token:
            raise ValueError(f"pooling={pooling!r} requires use_cls_token=True.")
        is_dual = pooling in ("certainty_mean", "dual")

        cls_vec = None
        if self.use_cls_token:
            cls_vec = x[:, 0, :]
            x = x[:, 1:, :]

        tokens = x
        if pooling == "mean":
            x = jnp.mean(x, axis=1)
            representation = jax.lax.stop_gradient(x)
        else:
            z = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
            c = z / (1.0 + z)
            xf = x.astype(jnp.float32)
            x_cert = (
                jnp.sum(xf * c, axis=1) / jnp.clip(jnp.sum(c, axis=1), min=1e-8)
            ).astype(x.dtype)
            if pooling == "cls":
                x = x_cert
                representation = jax.lax.stop_gradient(cls_vec)
            elif pooling == "cls_certainty":
                x = x_cert
                representation = jax.lax.stop_gradient(
                    jnp.concatenate([cls_vec, x_cert], axis=-1)
                )
            elif pooling == "cls_dual":
                x_mean = jnp.mean(x, axis=1)
                x = x_cert
                representation = jax.lax.stop_gradient(
                    jnp.concatenate([cls_vec, x_cert, x_mean], axis=-1)
                )
            elif is_dual:
                x_mean = jnp.mean(x, axis=1)
                x = x_cert
                representation = jax.lax.stop_gradient(
                    jnp.concatenate([x_cert, x_mean], axis=-1)
                )
            else:
                x = x_cert
                representation = jax.lax.stop_gradient(x)
        return x, representation, tokens

    @nn.compact
    def heads_from_pooled(self, x, representation, tokens, train: bool = True):
        """Detached online monitoring probe + 3-layer SiLU-BatchNorm spatial projection head."""
        if self.token_head and tokens is None:
            raise ValueError("heads_from_pooled: token_head=True requires tokens.")

        representation_linear = None
        if self.num_classes is not None:
            probe_in = representation
            existing_hl = (
                self.variables.get("params", {})
                .get("head_linear", {})
                .get("kernel")
            )
            if (
                existing_hl is not None
                and existing_hl.shape[0] != representation.shape[-1]
                and existing_hl.shape[0] == x.shape[-1]
            ):
                probe_in = jax.lax.stop_gradient(x)
            representation_linear = nn.Dense(
                self.num_classes,
                kernel_init=nn.initializers.truncated_normal(stddev=0.02),
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="head_linear",
            )(probe_in)

        centroids = None
        if self.out_dims is not None:
            if self.num_classes is not None:
                centroids = self.param(
                    "centroids",
                    nn.initializers.he_normal(),
                    (self.num_classes, self.num_classes),
                    jnp.float32,
                )

            head_input = tokens if self.token_head else x
            if self.use_mlp_head:
                head_dim = head_input.shape[-1]
                mlp_h = (
                    int(self.mlp_head_hidden_dim)
                    if int(self.mlp_head_hidden_dim) > 0
                    else 2 * head_dim
                )
                h = nn.Dense(
                    mlp_h,
                    kernel_init=nn.initializers.he_normal(),
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    name="mlp_head_1",
                )(head_input)
                h = nn.BatchNorm(
                    use_running_average=not train,
                    name="mlp_bn_1",
                    axis_name="batch",
                    dtype=jnp.float32,
                )(h)
                h = nn.silu(h)
                h = nn.Dense(
                    mlp_h,
                    kernel_init=nn.initializers.he_normal(),
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    name="mlp_head_2",
                )(h)
                h = nn.BatchNorm(
                    use_running_average=not train,
                    name="mlp_bn_2",
                    axis_name="batch",
                    dtype=jnp.float32,
                )(h)
                h = nn.silu(h)
                logits = nn.Dense(
                    self.out_dims,
                    kernel_init=nn.initializers.he_normal(),
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    name="mlp_head_out",
                )(h)
            else:
                logits = nn.Dense(
                    self.out_dims,
                    kernel_init=nn.initializers.he_normal(),
                    dtype=self.dtype,
                    param_dtype=jnp.float32,
                    name="head",
                )(head_input)
            return representation, representation_linear, logits, centroids

        return representation, representation_linear, representation, centroids

    @nn.compact
    def cls_head_forward(self, cls_tokens, train: bool = True):
        """Dedicated 3-layer SiLU-BatchNorm projection head for the directional [CLS] branch."""
        if self.out_dims is None:
            return cls_tokens
        if self.use_mlp_head:
            head_dim = cls_tokens.shape[-1]
            mlp_h = (
                int(self.mlp_head_hidden_dim)
                if int(self.mlp_head_hidden_dim) > 0
                else 2 * head_dim
            )
            c = nn.Dense(
                mlp_h,
                kernel_init=nn.initializers.he_normal(),
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="cls_mlp_head_1",
            )(cls_tokens)
            c = nn.BatchNorm(
                use_running_average=not train,
                use_fast_variance=False,
                name="cls_mlp_bn_1",
                axis_name="batch",
                dtype=jnp.float32,
            )(c)
            c = nn.silu(c)
            c = nn.Dense(
                mlp_h,
                kernel_init=nn.initializers.he_normal(),
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="cls_mlp_head_2",
            )(c)
            c = nn.BatchNorm(
                use_running_average=not train,
                use_fast_variance=False,
                name="cls_mlp_bn_2",
                axis_name="batch",
                dtype=jnp.float32,
            )(c)
            c = nn.silu(c)
            return nn.Dense(
                self.out_dims,
                kernel_init=nn.initializers.he_normal(),
                dtype=self.dtype,
                param_dtype=jnp.float32,
                name="cls_mlp_head_out",
            )(c)
        return nn.Dense(
            self.out_dims,
            kernel_init=nn.initializers.he_normal(),
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="cls_head_linear",
        )(cls_tokens)

    @nn.compact
    def roi_predictor_forward(self, local_patch_tokens):
        """1-homogeneous radial-norm-preserving tangent residual predictor on local tokens."""
        d_hid = local_patch_tokens.shape[-1]
        x_f32 = local_patch_tokens.astype(jnp.float32)
        r_x = jnp.sqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + 1e-12)
        h = nn.LayerNorm(dtype=jnp.float32, name="roi_pred_ln")(x_f32)
        h = nn.silu(h)
        delta = nn.Dense(
            d_hid,
            use_bias=False,
            kernel_init=nn.initializers.truncated_normal(stddev=0.02),
            dtype=self.dtype,
            param_dtype=jnp.float32,
            name="roi_pred_proj",
        )(h.astype(self.dtype)).astype(jnp.float32)
        roi_gain = self.param(
            "roi_pred_gain",
            nn.initializers.constant(0.35),
            (d_hid,),
            jnp.float32,
        )
        eff_gain = 1.5 * jnp.tanh(roi_gain)
        raw = x_f32 + r_x * eff_gain * delta
        r_raw = jnp.sqrt(jnp.mean(jnp.square(raw), axis=-1, keepdims=True) + 1e-12)
        return raw * (r_x / r_raw)

    @nn.compact
    def head_forward(self, x, x_prenorm=None, train: bool = True, pooling=None):
        """Pool spatial tokens and apply online probe + spatial SSL projection head."""
        x_pool, representation, tokens = self.pool_tokens(
            x, x_prenorm, pooling=pooling
        )
        return self.heads_from_pooled(x_pool, representation, tokens, train=train)

    def extract_n_last_blocks(
        self,
        x,
        n_last_blocks: int = 1,
        train: bool = False,
        pooling=None,
        return_probe_outputs: bool = False,
    ):
        """Extract concatenated representations over the last ``n_last_blocks`` Transformer layers."""
        k = max(1, int(n_last_blocks))
        eff_pool = self.pooling if pooling is None else pooling
        is_dual = eff_pool in ("certainty_mean", "dual")
        if k == 1:
            tokens, x_prenorm = self.encode_tokens(x, train=train, return_last_n=1)
            last_tok, last_pre = tokens, x_prenorm
            if is_dual:
                po_cert = self.pool_tokens(tokens, x_prenorm, pooling="certainty")
                po_mean = self.pool_tokens(tokens, x_prenorm, pooling="mean")
                rep_concat = jnp.concatenate([po_cert[1], po_mean[1]], axis=-1)
                pooled_last = po_cert
            elif eff_pool == "cls_certainty":
                po_cls = self.pool_tokens(tokens, x_prenorm, pooling="cls")
                po_cert = self.pool_tokens(tokens, x_prenorm, pooling="certainty")
                rep_concat = jnp.concatenate([po_cls[1], po_cert[1]], axis=-1)
                pooled_last = po_cert
            elif eff_pool == "cls_dual":
                po_cls = self.pool_tokens(tokens, x_prenorm, pooling="cls")
                po_cert = self.pool_tokens(tokens, x_prenorm, pooling="certainty")
                po_mean = self.pool_tokens(tokens, x_prenorm, pooling="mean")
                rep_concat = jnp.concatenate(
                    [po_cls[1], po_cert[1], po_mean[1]], axis=-1
                )
                pooled_last = po_cert
            else:
                pooled_last = self.pool_tokens(tokens, x_prenorm, pooling=eff_pool)
                rep_concat = pooled_last[1]
        else:
            tok_list, pre_list = self.encode_tokens(x, train=train, return_last_n=k)
            last_tok, last_pre = tok_list[-1], pre_list[-1]
            if is_dual:
                cert_list = [
                    self.pool_tokens(t_i, p_i, pooling="certainty")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                mean_list = [
                    self.pool_tokens(t_i, p_i, pooling="mean")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                rep_concat = jnp.concatenate(
                    [po[1] for po in cert_list] + [po[1] for po in mean_list],
                    axis=-1,
                )
                pooled_last = cert_list[-1]
            elif eff_pool == "cls_certainty":
                cls_list = [
                    self.pool_tokens(t_i, p_i, pooling="cls")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                cert_list = [
                    self.pool_tokens(t_i, p_i, pooling="certainty")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                rep_concat = jnp.concatenate(
                    [po[1] for po in cls_list] + [po[1] for po in cert_list],
                    axis=-1,
                )
                pooled_last = cert_list[-1]
            elif eff_pool == "cls_dual":
                cls_list = [
                    self.pool_tokens(t_i, p_i, pooling="cls")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                cert_list = [
                    self.pool_tokens(t_i, p_i, pooling="certainty")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                mean_list = [
                    self.pool_tokens(t_i, p_i, pooling="mean")
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                rep_concat = jnp.concatenate(
                    [po[1] for po in cls_list]
                    + [po[1] for po in cert_list]
                    + [po[1] for po in mean_list],
                    axis=-1,
                )
                pooled_last = cert_list[-1]
            else:
                pooled_list = [
                    self.pool_tokens(t_i, p_i, pooling=eff_pool)
                    for t_i, p_i in zip(tok_list, pre_list)
                ]
                rep_concat = jnp.concatenate([po[1] for po in pooled_list], axis=-1)
                pooled_last = pooled_list[-1]

        if return_probe_outputs:
            pooled_last_mode = (
                "certainty"
                if (is_dual or eff_pool in ("cls_certainty", "cls_dual"))
                else eff_pool
            )
            base_probe_pool = (
                self.probe_pooling if self.probe_pooling is not None else self.pooling
            )
            if base_probe_pool != pooled_last_mode:
                pooled_for_probe = self.pool_tokens(
                    last_tok, last_pre, pooling=base_probe_pool
                )
            else:
                pooled_for_probe = pooled_last
            _, rep_linear, logits, centroids = self.heads_from_pooled(
                *pooled_for_probe, train=train
            )
            return rep_concat, rep_linear, logits, centroids
        return rep_concat

    def __call__(self, x, train: bool = True, drop_path_scale=None):
        tokens, x_prenorm = self.encode_tokens(
            x, train=train, drop_path_scale=drop_path_scale
        )
        out = self.head_forward(tokens, x_prenorm, train=train)
        if self.cls_head:
            if not self.use_cls_token:
                raise ValueError("cls_head=True requires use_cls_token=True.")
            _ = self.cls_head_forward(tokens[:, 0, :], train=train)
        if self.roi_head:
            patch_toks = tokens[:, 1:, :] if self.use_cls_token else tokens
            _ = self.roi_predictor_forward(patch_toks)
        return out


def ViT_Tiny(
    num_classes: int,
    patch_size: int = 16,
    out_dims: Optional[int] = None,
    dtype=jnp.float32,
    **kwargs,
):
    return VisionTransformer(
        patch_size=patch_size,
        hidden_size=192,
        num_layers=12,
        mlp_dim=768,
        num_heads=3,
        num_classes=num_classes,
        out_dims=out_dims,
        dtype=dtype,
        **kwargs,
    )


def ViT_Small(
    num_classes: int,
    patch_size: int = 16,
    out_dims: Optional[int] = None,
    dtype=jnp.float32,
    **kwargs,
):
    return VisionTransformer(
        patch_size=patch_size,
        hidden_size=384,
        num_layers=12,
        mlp_dim=1536,
        num_heads=6,
        num_classes=num_classes,
        out_dims=out_dims,
        dtype=dtype,
        **kwargs,
    )


def ViT_Base(
    num_classes: int,
    patch_size: int = 16,
    out_dims: Optional[int] = None,
    dtype=jnp.float32,
    **kwargs,
):
    return VisionTransformer(
        patch_size=patch_size,
        hidden_size=768,
        num_layers=12,
        mlp_dim=3072,
        num_heads=12,
        num_classes=num_classes,
        out_dims=out_dims,
        dtype=dtype,
        **kwargs,
    )


def ViT_Large(
    num_classes: int,
    patch_size: int = 16,
    out_dims: Optional[int] = None,
    dtype=jnp.float32,
    **kwargs,
):
    return VisionTransformer(
        patch_size=patch_size,
        hidden_size=1024,
        num_layers=24,
        mlp_dim=4096,
        num_heads=16,
        num_classes=num_classes,
        out_dims=out_dims,
        dtype=dtype,
        **kwargs,
    )
