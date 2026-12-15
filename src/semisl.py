# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

"""Euclidean Semi-Supervised Learning (Semi-SL) objectives & abstention utilities.

Implements the Appendix D Semi-SL and tri-modal abstention suite, extended to
``K >= 1`` sub-prototypes per class ``(C, K, D)`` in a regularized within-class ZCA
Mahalanobis chart:
1. ``build_stratified_label_mask``: Deterministic class-balanced 1% / 10% label splits.
2. ``fit_within_class_zca`` & ``init_subprototypes_kmeans``: Closed-form Ledoit-Wolf-shrunk
   within-class ZCA whitening chart ``(x - mu) @ W_zca`` (eliminating unwhitened encoder
   anisotropy using only labeled training features) + deterministic per-class K-means++ with
   empirical-Bayes cluster-size shrinkage toward the class mean.
3. ``compute_euclidean_semisl_loss``: Unified Euclidean Multi-Prototype + Instance Star
   Graph in unnormalized $\\mathbb{R}^d$, supporting both legacy ``(C, D)`` and multi-mode
   ``(C, K, D)`` class prototypes with:
   - Responsibility-weighted soft-min Euclidean class distances (replication-invariant across
     ``K`` with zero multiplicity bonus for collapsed sub-prototypes),
   - Sub-prototype-aware SupCon + positive/negative-decoupled star BCE (eliminating
     fractional-target self-repulsion on accepted pseudo-labels and false-negative
     prototype repulsion on abstained unlabeled samples),
   - Unlabeled planetary instance anchors ($\\boldsymbol{\\mu}_n^{\\text{inst}}$), and
   - Tri-Modal ($z_n, \\bar{\\rho}_n, D_{\\min}, p_{\\max}$)-gated pseudo-labeling with
     open-set dustbin posterior and optional noise-free EMA teacher views/prototypes.
4. ``compute_fixmatch_loss``: Standard Softmax-Threshold FixMatch baseline
   ($\\max_c P(c|\\mathbf{x}_w) \\ge \\tau$), supporting Barron (``arXiv:2610.31642``)
   and standard cross-entropy / softmax.
5. ``compute_trimodal_confidence`` & ``auroc_and_fpr95``: Zero-cost epistemic + aleatoric +
   multi-prototype open-set posterior confidence scoring and OOD/background abstention metrics.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
import optax

from src.barron_softmax import barron_cross_entropy, barron_softmax
from src.loss import (
    _compute_auto_pos_scale,
    _pairwise_dist_matrix,
    _view_certainty_stats,
    log1mexp,
    planetary_centroid,
)

ALPHA = 0.9


@dataclass(frozen=True)
class SemiSslOptions:
    """Static options for the Unified Euclidean Multi-Prototype + Instance Star Semi-SL loss."""

    num_classes: int = 100
    num_subprototypes: int = 4
    subproto_temp: float = 0.0
    subproto_shrinkage: float = 0.40
    student_submode_scale: float = 0.0
    proto_div_weight: float = 0.02
    proto_div_sigma_sq: float = 0.02
    proto_tether_weight: float = 0.05
    proto_em_weight: float = 0.35
    proto_em_unlabeled_scale: float = 0.25
    teacher_views: int = 0
    star_loss_weight: float = 1.0
    center_loss_weight: float = 1.0
    mag_gate_mode: str = "maxent_half"
    mag_gate_z0: float = 0.05
    mag_gate_width: float = 0.25
    mag_gate_cmax: float = 0.5
    pos_scale_mode: str = "inv_m"
    ssl_bce_mode: str = "barron"
    ce_mode: str = "barron"
    sup_ce_weight: float = 1.0
    pseudo_ce_weight: float = 1.0
    proto_dist_temp: float = 8.0
    proto_barrier_weight: float = 0.05
    use_supcon_links: bool = True
    use_trimodal_pseudolabel: bool = True
    scale_normalize: bool = True
    tau_z: float = 0.15
    tau_rho: float = 0.35
    r_capture: float = 0.55
    tau_p: float = 0.45
    radial_gamma: float = 2.0
    posterior_power: float = 0.80
    pseudo_weight: float = 1.0


def calibrate_tau_p_for_num_classes(
    tau_p_ref: float, num_classes: int, ref_classes: int = 100
) -> float:
    """Scale posterior gate ``tau_p`` across class count ``C`` with fixed Bayes factor ``Lambda``.

    Preserves the per-competitor likelihood ratio
    ``Lambda = (ref_classes - 1) * tau_p_ref / (1 - tau_p_ref)`` so that
    ``tau_p(C) = Lambda / (Lambda + (C - 1))`` equals ``tau_p_ref`` at ``C == ref_classes``
    (e.g. ``0.82`` on CIFAR-100) while preventing 99%+ pseudo-label starvation at ``C = 1000``.
    """
    tau = float(np.clip(tau_p_ref, 0.0, 1.0))
    if tau <= 0.0 or tau >= 1.0 or num_classes <= 1 or ref_classes <= 1:
        return tau
    bayes_factor = float(ref_classes - 1) * tau / max(1.0 - tau, 1e-12)
    return float(bayes_factor / (bayes_factor + float(num_classes - 1)))


def build_stratified_label_mask(
    labels: np.ndarray,
    label_fraction: float,
    num_classes: int | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Return boolean mask of shape ``(N,)`` selecting an exact class-stratified subset.

    Guarantees at least 1 labeled example per present class whenever ``0 < label_fraction < 1``.
    """
    labels_np = np.asarray(labels, dtype=np.int64).ravel()
    n_total = labels_np.shape[0]
    if label_fraction >= 1.0:
        return np.ones(n_total, dtype=bool)
    if label_fraction <= 0.0:
        return np.zeros(n_total, dtype=bool)

    classes = np.arange(num_classes) if num_classes is not None else np.unique(labels_np)
    rng = np.random.default_rng(seed)
    mask = np.zeros(n_total, dtype=bool)
    for c in classes:
        idx = np.flatnonzero(labels_np == c)
        if idx.size == 0:
            continue
        k = max(1, int(round(idx.size * label_fraction)))
        k = min(k, idx.size)
        chosen = rng.choice(idx, size=k, replace=False)
        mask[chosen] = True
    return mask


def apply_label_mask(labels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Return copy of ``labels`` with unlabeled entries set to ``-1``."""
    out = np.asarray(labels, dtype=np.int32).copy()
    out[~np.asarray(mask, dtype=bool)] = -1
    return out


def fit_within_class_zca(
    lbl_embs: np.ndarray,
    y_labeled: np.ndarray,
    num_classes: int,
    *,
    min_shrinkage: float = 0.05,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit regularized within-class ZCA Mahalanobis chart ``(x - mu) @ W_zca`` from labeled features.

    Estimates the pooled within-class covariance ``Sigma_W`` on ``lbl_embs`` ``(N, D)`` using
    shrinkage ``gamma = max(min_shrinkage, D / (D + df_w))`` toward ``(tr(Sigma_W) / D) I_D``,
    then scales ``W_zca`` so whitened labeled features have unit per-coordinate RMS
    (``mean(((x - mu) @ W_zca)^2) == 1``).

    Handles empty inputs, ``<= 1`` sample per class (``df_w <= 0``), negative/masked labels,
    and zero-variance degenerate embeddings without NaNs or singular inverses.
    """
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    embs = np.asarray(lbl_embs, dtype=np.float64)
    labels = np.asarray(y_labeled, dtype=np.int64).ravel()
    if embs.ndim != 2 or embs.shape[1] < 1:
        raise ValueError(f"lbl_embs must be 2D (N, D>=1), got shape {embs.shape}")
    if labels.shape[0] != embs.shape[0]:
        raise ValueError(
            f"y_labeled length {labels.shape[0]} must match lbl_embs rows {embs.shape[0]}"
        )

    n, d = embs.shape
    if n == 0:
        return np.zeros((d,), dtype=np.float32), np.eye(d, dtype=np.float32)

    valid = (labels >= 0) & (labels < num_classes)
    embs_v = embs[valid] if np.any(valid) else embs
    labels_v = labels[valid] if np.any(valid) else np.zeros((n,), dtype=np.int64)
    n_v = embs_v.shape[0]
    mu_g = embs_v.mean(axis=0)

    uniq_c, inv_idx, counts = np.unique(
        labels_v, return_inverse=True, return_counts=True
    )
    df_w = int(n_v - uniq_c.size)

    if df_w >= 1 and np.any(valid):
        cls_sums = np.zeros((uniq_c.size, d), dtype=np.float64)
        np.add.at(cls_sums, inv_idx, embs_v)
        cls_means = cls_sums / counts[:, None]
        res = embs_v - cls_means[inv_idx]
        cov = (res.T @ res) / float(df_w)
        df_eff = df_w
    elif n_v > 1:
        res_tot = embs_v - mu_g[None, :]
        cov = (res_tot.T @ res_tot) / float(n_v - 1)
        df_eff = n_v - 1
    else:
        return mu_g.astype(np.float32), np.eye(d, dtype=np.float32)

    tr = float(np.trace(cov))
    if not np.isfinite(tr) or tr <= 1e-12 * d:
        tot_sq = float(np.mean(np.square(embs_v - mu_g[None, :])))
        scale = 1.0 / np.sqrt(tot_sq) if (np.isfinite(tot_sq) and tot_sq > 1e-12) else 1.0
        return mu_g.astype(np.float32), (np.eye(d, dtype=np.float64) * scale).astype(np.float32)

    shrink = float(np.clip(max(min_shrinkage, float(d) / float(d + df_eff)), 0.0, 1.0))
    iso_var = tr / float(d)
    cov_reg = (1.0 - shrink) * cov + shrink * iso_var * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    eig_floor = max(float(eps), 1e-6 * iso_var)
    inv_sqrt = 1.0 / np.sqrt(np.maximum(eigvals, eig_floor))
    w_zca = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T

    lbl_white = (embs_v - mu_g[None, :]) @ w_zca
    rms = float(np.sqrt(np.mean(np.square(lbl_white))))
    if np.isfinite(rms) and rms > 1e-8:
        w_zca = w_zca / rms

    return mu_g.astype(np.float32), w_zca.astype(np.float32)


def init_subprototypes_kmeans(
    lbl_embs: np.ndarray,
    y_labeled: np.ndarray,
    num_classes: int,
    num_subprototypes: int = 4,
    *,
    seed: int = 42,
    n_iters: int = 15,
    prior_strength: float = 2.0,
    init_offsets: np.ndarray | None = None,
) -> np.ndarray:
    """Initialize ``(C, K, D)`` sub-prototypes via per-class K-means++ and empirical-Bayes shrinkage.

    - At ``K = 1``, returns exact per-class labeled means ``(C, 1, D)`` (with small Gaussian
      fallback around the global mean if a class has zero labeled samples).
    - At ``K > 1``, runs deterministic K-means++ (or warm-starts at ``cls_mean + init_offsets[c]``
      when ``init_offsets`` is provided to preserve sub-mode slot permutation across epochs) +
      ``n_iters`` Lloyd updates per class and applies hierarchical cluster-count shrinkage
      ``n_{c,k} / (n_{c,k} + prior_strength)`` toward the class mean.
    """
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    if num_subprototypes < 1:
        raise ValueError(f"num_subprototypes must be >= 1, got {num_subprototypes}")

    embs = np.asarray(lbl_embs, dtype=np.float32)
    labels = np.asarray(y_labeled, dtype=np.int64).ravel()
    if embs.ndim != 2:
        raise ValueError(f"lbl_embs must be 2D (N, D), got shape {embs.shape}")
    d = embs.shape[1]
    k_sub = int(num_subprototypes)
    offsets_arr = (
        np.asarray(init_offsets, dtype=np.float32)
        if init_offsets is not None
        else None
    )

    rng = np.random.default_rng(seed)
    if embs.shape[0] > 0:
        global_mean = embs.mean(axis=0, dtype=np.float64).astype(np.float32)
        global_std = max(float(np.std(embs)), 0.1)
    else:
        global_mean = np.zeros((d,), dtype=np.float32)
        global_std = 0.1

    out = np.empty((num_classes, k_sub, d), dtype=np.float32)
    for c in range(num_classes):
        pts = embs[labels == c]
        n_c = pts.shape[0]
        if n_c == 0:
            out[c] = global_mean[None, :] + rng.normal(
                0.0, 0.1 * global_std, size=(k_sub, d)
            ).astype(np.float32)
            continue

        cls_mean = pts.mean(axis=0, dtype=np.float64).astype(np.float32)
        if k_sub == 1:
            out[c, 0] = cls_mean
            continue

        cls_std = max(float(np.std(pts)), 1e-3 * global_std)
        if n_c <= k_sub:
            centers = np.empty((k_sub, d), dtype=np.float32)
            centers[:n_c] = pts
            counts = np.ones((k_sub,), dtype=np.float32)
            if n_c < k_sub:
                extra_idx = rng.choice(n_c, size=(k_sub - n_c), replace=True)
                jitter = rng.normal(
                    0.0, 0.05 * cls_std, size=(k_sub - n_c, d)
                ).astype(np.float32)
                centers[n_c:] = pts[extra_idx] + jitter
                counts[n_c:] = 0.5
            alpha = (counts / (counts + max(prior_strength, 0.0)))[:, None]
            out[c] = alpha * centers + (1.0 - alpha) * cls_mean[None, :]
            continue

        if offsets_arr is not None and offsets_arr.shape == (num_classes, k_sub, d):
            centers = (cls_mean[None, :] + offsets_arr[c]).astype(np.float32, copy=True)
        else:
            # K-means++ seeding anchored at the medoid-to-mean exemplar for outlier robustness.
            centers = np.empty((k_sub, d), dtype=np.float32)
            dist_to_mean = np.sum(np.square(pts - cls_mean[None, :]), axis=-1)
            first_idx = int(np.argmin(dist_to_mean))
            centers[0] = pts[first_idx]
            min_sq = np.sum(np.square(pts - centers[0:1]), axis=-1)

            for k in range(1, k_sub):
                total_sq = float(np.sum(min_sq))
                if total_sq > 1e-12 and np.isfinite(total_sq):
                    probs = np.maximum(min_sq, 0.0) / total_sq
                    probs = probs / np.sum(probs)
                    idx = int(rng.choice(n_c, p=probs))
                else:
                    idx = k % n_c
                centers[k] = pts[idx]
                new_sq = np.sum(np.square(pts - centers[k : k + 1]), axis=-1)
                min_sq = np.minimum(min_sq, new_sq)

        counts = np.ones((k_sub,), dtype=np.float32)
        for _ in range(max(1, n_iters)):
            # (n_c, k_sub) squared Euclidean distances
            d_mat = np.sum(
                np.square(pts[:, None, :] - centers[None, :, :]), axis=-1
            )
            assign = np.argmin(d_mat, axis=-1)
            min_d = d_mat[np.arange(n_c), assign]
            for k in range(k_sub):
                m_k = assign == k
                cnt = int(np.sum(m_k))
                if cnt > 0:
                    centers[k] = pts[m_k].mean(axis=0, dtype=np.float64).astype(np.float32)
                    counts[k] = float(cnt)
                else:
                    farthest = int(np.argmax(min_d))
                    centers[k] = pts[farthest]
                    min_d[farthest] = 0.0
                    counts[k] = 1.0

        alpha = (counts / (counts + max(prior_strength, 0.0)))[:, None]
        out[c] = alpha * centers + (1.0 - alpha) * cls_mean[None, :]

    return out


def _as_3d_prototypes(class_prototypes: jax.Array) -> jax.Array:
    """Normalize ``(C, D)`` or ``(C, K, D)`` class prototypes to ``(C, K, D)``."""
    if class_prototypes.ndim == 2:
        return class_prototypes[:, None, :]
    if class_prototypes.ndim == 3:
        return class_prototypes
    raise ValueError(
        f"class_prototypes must have shape (C, D) or (C, K, D), got {class_prototypes.shape}."
    )


def _prototype_ref_sq(proto_f32: jax.Array) -> jax.Array:
    """Spread-stable prototype reference scale ``max(bary_sq, 0.5 * total_sq, 1e-8)``.

    Uses per-class barycenters ``bary_sq = mean(mean_k(mu)^2)`` in the standard multi-class
    regime (where ``bary_sq >= 0.5 * total_sq``, making scale normalization strictly invariant
    to moderate intra-class sub-prototype spread), with a ``0.5 * total_sq`` floor for
    antipodal zero-barycenter constellations (e.g. symmetric ``+/-v`` sub-modes).
    """
    proto_3d = _as_3d_prototypes(proto_f32)
    bary_sq = jnp.mean(jnp.square(jnp.mean(proto_3d, axis=1)))
    total_sq = jnp.mean(jnp.square(proto_3d))
    return jnp.maximum(jnp.maximum(bary_sq, 0.5 * total_sq), 1e-8)


def _subproto_distances_and_responsibilities(
    emb_f32: jax.Array,
    proto_3d: jax.Array,
    *,
    dist_temp: float = 8.0,
    subproto_temp: float = 0.0,
    ce_mode: str = "barron",
    scale_normalize: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(eff_dist, sub_dist, sub_resp)`` for ``emb`` ``(..., d)`` vs ``proto`` ``(C, K, d)``.

    Uses responsibility-weighted Euclidean distance ``sum_k stop_gradient(r_{c,k}) * D_{c,k}``
    where ``r_{c,k} = softmax_k(-gamma * D_{c,k})``:
    - Exact identity ``eff_dist == D_{c,0}`` at ``K = 1``,
    - Strictly replication-invariant (duplicating a prototype ``K`` times gives zero ``+log K``
      logit bonus, eliminating collapse incentive), and
    - Exact soft-EM responsibility Jacobian ``d eff_dist / d D_{c,k} = r_{c,k}``.
    """
    d = emb_f32.shape[-1]
    k_sub = proto_3d.shape[1]
    x_sq = jnp.mean(jnp.square(emb_f32), axis=-1)[..., None, None]  # (..., 1, 1)
    p_sq = jnp.mean(jnp.square(proto_3d), axis=-1)  # (C, K)
    dot = jnp.einsum("...d,ckd->...ck", emb_f32, proto_3d) / d  # (..., C, K)
    sub_dist = jnp.maximum(x_sq + p_sq - 2.0 * dot, 0.0)
    if scale_normalize:
        ref_sq = jax.lax.stop_gradient(_prototype_ref_sq(proto_3d))
        sub_dist = sub_dist / ref_sq

    if k_sub == 1:
        sub_resp = jnp.ones_like(sub_dist)
        eff_dist = sub_dist[..., 0]
    else:
        gamma = subproto_temp if subproto_temp > 0.0 else max(float(dist_temp), 1.0)
        resp_logits = -gamma * sub_dist
        sub_resp = (
            barron_softmax(resp_logits, axis=-1)
            if ce_mode == "barron"
            else jax.nn.softmax(resp_logits, axis=-1)
        )
        # Collapse-free Barron equal-prior Gaussian Mixture effective distance:
        # eff_dist = D_{c,k*} + (log(K) - log1p(sum_{j != k*} exp(-gamma*(D_{c,j} - D_{c,k*})))) / gamma.
        # Satisfies exact K=1 identity, exact K-replication invariance (zero +log K collapse bonus),
        # exact responsibility gradient d eff_dist / d D_{c,k} == r_{c,k}, and eliminates the
        # +H(r)/gamma entropy over-penalty of sum_k r_{c,k} * D_{c,k} on multi-modal classes.
        i_min = jnp.argmin(sub_dist, axis=-1)
        d_min = jnp.take_along_axis(sub_dist, i_min[..., None], axis=-1)[..., 0]
        if ce_mode == "barron":
            is_min = jax.nn.one_hot(i_min, k_sub, dtype=bool, axis=-1)
            shifted = jnp.where(is_min, 0.0, -gamma * (sub_dist - d_min[..., None]))
            s_other = jnp.sum(jnp.where(is_min, 0.0, jnp.exp(shifted)), axis=-1)
            lse_gain = jnp.log(float(k_sub)) - jnp.log1p(s_other)
            eff_dist = jnp.maximum(d_min + lse_gain / gamma, 0.0)
        else:
            lse = jax.scipy.special.logsumexp(resp_logits, axis=-1)
            eff_dist = jnp.maximum(-(lse - jnp.log(float(k_sub))) / gamma, 0.0)
    return eff_dist, sub_dist, sub_resp


def prototype_logits_from_embeddings(
    emb: jax.Array,
    class_prototypes: jax.Array,
    dist_temp: float = 8.0,
    *,
    subproto_temp: float = 0.0,
    ce_mode: str = "barron",
    scale_normalize: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute negative scaled Euclidean class distances ``-temp * D_eff(x, mu_c)``.

    Supports both single-prototype ``(C, D)`` and multi-prototype ``(C, K, D)`` shapes.
    When ``scale_normalize=True`` (default), squared distances are normalized by
    ``stop_gradient(mean(class_prototypes^2))``, making prototype logits and
    nearest-prototype distances strictly invariant to positive rescaling ``s > 0``
    of ``(emb, class_prototypes)``.
    """
    emb_f32 = emb.astype(jnp.float32)
    proto_3d = _as_3d_prototypes(class_prototypes.astype(jnp.float32))
    eff_dist, _, _ = _subproto_distances_and_responsibilities(
        emb_f32,
        proto_3d,
        dist_temp=dist_temp,
        subproto_temp=subproto_temp,
        ce_mode=ce_mode,
        scale_normalize=scale_normalize,
    )
    logits = -dist_temp * eff_dist
    return logits, eff_dist


def compute_trimodal_confidence(
    emb: jax.Array,
    class_prototypes: jax.Array,
    *,
    mag_gate_mode: str = "maxent_half",
    mag_gate_z0: float = 0.05,
    mag_gate_width: float = 0.25,
    mag_gate_cmax: float = 0.5,
    tau_z: float = 0.15,
    tau_rho: float = 0.35,
    r_capture: float = 0.55,
    tau_p: float = 0.45,
    dist_temp: float = 8.0,
    subproto_temp: float = 0.0,
    radial_gamma: float = 2.0,
    posterior_power: float = 0.80,
    ce_mode: str = "barron",
    scale_normalize: bool = True,
) -> dict[str, jax.Array]:
    """Compute scale-invariant Tri-Modal + Multi-Prototype Open-Set Posterior confidence on ``(N, M, d)``."""
    emb_f32 = emb.astype(jnp.float32)
    proto_3d = _as_3d_prototypes(class_prototypes.astype(jnp.float32))
    if scale_normalize:
        inv_scale = jax.lax.rsqrt(_prototype_ref_sq(proto_3d))
        emb_eval = emb_f32 * inv_scale
        proto_eval = proto_3d * inv_scale
    else:
        emb_eval = emb_f32
        proto_eval = proto_3d

    (
        _view_certainty,
        _view_uncertainty,
        view_weight,
        _sample_certainty,
        _view_noise,
        _view_temp,
        c_mag,
        snr,
    ) = _view_certainty_stats(
        emb_eval, mag_gate_mode, mag_gate_z0, mag_gate_width, mag_gate_cmax
    )
    z_view = jnp.mean(jnp.square(emb_eval), axis=-1)  # (N, M)
    z_mean = jnp.mean(z_view, axis=1)  # (N,)
    rho_mean = jnp.mean(snr.squeeze(-1), axis=1)  # (N,)
    cmag_mean = jnp.mean(c_mag.squeeze(-1), axis=1)  # (N,)

    # Prototype matching uses the certainty-weighted MAP centroid (\sum_m w_m x_m, \sum_m w_m = 1),
    # living at unshrunk view scale to match class_prototypes without (1 - \bar{c})^2 norm bias.
    mu_inst_eval = jnp.sum(emb_eval * view_weight, axis=1)  # (N, d)
    mu_inst_raw = jnp.sum(emb_f32 * view_weight, axis=1)  # (N, d)
    proto_dist, sub_dist, sub_resp = _subproto_distances_and_responsibilities(
        mu_inst_eval,
        proto_eval,
        dist_temp=dist_temp,
        subproto_temp=subproto_temp,
        ce_mode=ce_mode,
        scale_normalize=False,
    )
    proto_logits = -dist_temp * proto_dist
    dustbin_logit = jnp.full(
        (proto_logits.shape[0], 1),
        -dist_temp * r_capture,
        dtype=proto_logits.dtype,
    )
    open_logits = jnp.concatenate([proto_logits, dustbin_logit], axis=-1)
    if ce_mode == "barron":
        proto_probs = barron_softmax(proto_logits, axis=-1)
        open_probs = barron_softmax(open_logits, axis=-1)
    else:
        proto_probs = jax.nn.softmax(proto_logits, axis=-1)
        open_probs = jax.nn.softmax(open_logits, axis=-1)
    p_max = jnp.max(proto_probs, axis=-1)  # (N,)
    p_open_max = jnp.max(open_probs[:, :-1], axis=-1)  # (N,)
    min_proto_dist = jnp.min(proto_dist, axis=-1)  # (N,)
    pseudo_label = jnp.argmin(proto_dist, axis=-1).astype(jnp.int32)  # (N,)
    best_sub_for_pl = jnp.take_along_axis(
        sub_dist, pseudo_label[:, None, None], axis=1
    )[:, 0, :]
    best_subproto = jnp.argmin(best_sub_for_pl, axis=-1).astype(jnp.int32)  # (N,)
    proto_affinity = jnp.power(1.0 + min_proto_dist / ALPHA, -ALPHA)  # (N,)
    radial_affinity = jnp.exp(-radial_gamma * min_proto_dist)  # (N,)

    gate_z = z_mean > tau_z
    gate_rho = rho_mean > tau_rho
    gate_cap = min_proto_dist < r_capture
    gate_p = p_max >= tau_p
    gate_accept = gate_z & gate_rho & gate_cap & gate_p

    # Saturating epistemic + aleatoric gates combined with the Euclidean open-set posterior
    # P(c_hat | x, r_capture) and radial capture affinity reject both semantic OOD (low margin)
    # and dead-background noise (D_min > r_capture).
    z_sat = jnp.clip(z_mean / max(2.0 * tau_z, 0.25), 0.0, 1.0)
    rho_sat = jnp.clip(rho_mean / max(2.0 * tau_rho, 0.70), 0.0, 1.0)
    confidence_score = (
        z_sat
        * rho_sat
        * radial_affinity
        * jnp.power(jnp.maximum(p_open_max, 1e-8), posterior_power)
    )

    return {
        "mu_inst": mu_inst_raw,
        "z_mean": z_mean,
        "rho_mean": rho_mean,
        "cmag_mean": cmag_mean,
        "p_max": p_max,
        "p_open_max": p_open_max,
        "min_proto_dist": min_proto_dist,
        "proto_affinity": proto_affinity,
        "pseudo_label": pseudo_label,
        "best_subproto": best_subproto,
        "subproto_resp": sub_resp,
        "gate_z": gate_z,
        "gate_rho": gate_rho,
        "gate_cap": gate_cap,
        "gate_p": gate_p,
        "gate_accept": gate_accept,
        "confidence_score": confidence_score,
    }


def _weighted_star_bce(
    log_x: jax.Array, pos_w: jax.Array, neg_w: jax.Array, mode: str = "barron"
) -> jax.Array:
    """Decoupled positive/negative log-space BCE avoiding fractional-target self-repulsion."""
    if mode == "legacy":
        safe_log_x = jnp.clip(log_x, max=-1e-7)
        pos_term = jnp.where(pos_w <= 0.0, 0.0, -pos_w * safe_log_x)
        neg_term = jnp.where(neg_w <= 0.0, 0.0, -neg_w * log1mexp(safe_log_x))
        return pos_term + neg_term
    if mode == "barron":
        eps = jnp.finfo(jnp.float32).eps
        safe_for_1m = jnp.minimum(log_x, -eps)
        pos_term = jnp.where(pos_w <= 0.0, 0.0, -pos_w * log_x)
        neg_term = jnp.where(neg_w <= 0.0, 0.0, -neg_w * log1mexp(safe_for_1m))
        return pos_term + neg_term
    raise ValueError(f"ssl_bce_mode must be 'legacy' or 'barron', got {mode!r}.")


def compute_euclidean_semisl_loss(
    emb: jax.Array,
    labels: jax.Array,
    class_prototypes: jax.Array,
    options: SemiSslOptions = SemiSslOptions(),
    *,
    pseudo_active: bool | jax.Array = True,
    teacher_emb: jax.Array | None = None,
    teacher_prototypes: jax.Array | None = None,
    prior_prototypes: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Unified Multi-Prototype + Instance Star Graph Semi-SL loss in $\\mathbb{R}^d$."""
    emb_f32 = emb.astype(jnp.float32)
    proto_3d = _as_3d_prototypes(class_prototypes.astype(jnp.float32))
    proto_sg_3d = jax.lax.stop_gradient(proto_3d)
    teacher_proto_sg_3d = (
        jax.lax.stop_gradient(_as_3d_prototypes(teacher_prototypes.astype(jnp.float32)))
        if teacher_prototypes is not None
        else proto_sg_3d
    )
    N, M, d = emb_f32.shape
    C, k_sub, _ = proto_3d.shape
    k_proto = C * k_sub

    t_views = options.teacher_views if (0 < options.teacher_views < M) else 0
    (
        view_certainty,
        view_uncertainty,
        view_weight,
        sample_certainty,
        view_noise,
        _view_temp,
        c_mag,
        snr,
    ) = _view_certainty_stats(
        emb_f32,
        options.mag_gate_mode,
        options.mag_gate_z0,
        options.mag_gate_width,
        options.mag_gate_cmax,
        anchor_views=t_views,
    )

    emb_sq = jnp.mean(jnp.square(emb_f32), axis=-1, keepdims=True)  # (N, M, 1)
    if t_views > 0:
        mu_inst = planetary_centroid(
            emb_f32[:, :t_views, :], view_certainty[:, :t_views, :]
        )
        t_cert_mass = jnp.clip(
            jnp.sum(view_certainty[:, :t_views, :], axis=1, keepdims=True), min=1e-8
        )
        t_view_w = view_certainty[:, :t_views, :] / t_cert_mass
        mu_map = jnp.sum(emb_f32[:, :t_views, :] * t_view_w, axis=1)  # (N, d)
    else:
        mu_inst = planetary_centroid(emb_f32, view_certainty)  # (N, d)
        mu_map = jnp.sum(emb_f32 * view_weight, axis=1)  # (N, d)

    scale_factor = (
        _compute_auto_pos_scale(
            options.pos_scale_mode, M, view_certainty, view_weight, sample_certainty
        )
        if M > 1
        else 0.0
    )

    is_labeled = labels >= 0  # (N,)
    has_labeled = jnp.any(is_labeled)
    safe_labels = jnp.clip(labels, 0, C - 1)
    lbl_cls_oh = jax.nn.one_hot(safe_labels, C, dtype=jnp.float32)  # (N, C)
    present_cls_mask = (
        jnp.sum(lbl_cls_oh * is_labeled[:, None].astype(jnp.float32), axis=0) > 0.0
    )  # (C,)

    # Orthogonal decomposition proto_3d = proto_bary + proto_resid:
    # Discriminative star & CE losses translate class barycenters rigidly (zero differential
    # negative-class torque tearing intra-class sub-prototypes apart), while sub-mode residuals
    # proto_resid are updated strictly toward clean-teacher modes via Empirical-Bayes Soft-EM.
    stu_sub_scale = float(np.clip(options.student_submode_scale, 0.0, 1.0))
    proto_bary_all = jnp.mean(proto_3d, axis=1, keepdims=True)  # (C, 1, d)
    proto_resid_all = proto_3d - proto_bary_all  # (C, K, d), exact zero-sum across k
    proto_bary_lbl = jnp.where(
        present_cls_mask[:, None, None],
        proto_bary_all,
        jax.lax.stop_gradient(proto_bary_all),
    )
    proto_rigid_lbl = proto_bary_lbl + stu_sub_scale * jax.lax.stop_gradient(proto_resid_all)
    proto_labeled_flat = proto_rigid_lbl.reshape(k_proto, d)
    t_bary = jnp.mean(teacher_proto_sg_3d, axis=1, keepdims=True)
    t_resid = teacher_proto_sg_3d - t_bary
    teacher_proto_stu_flat = (t_bary + stu_sub_scale * t_resid).reshape(k_proto, d)

    self_mask_inst = jnp.broadcast_to(
        jnp.eye(N, dtype=bool).reshape(N, 1, N), (N, M, N)
    )
    dist_inst = _pairwise_dist_matrix(
        emb_f32, emb_sq, mu_inst, d, scale_factor, self_mask_inst
    )
    no_mask_proto = jnp.zeros((N, M, k_proto), dtype=bool)
    dist_proto_live = _pairwise_dist_matrix(
        emb_f32, emb_sq, proto_labeled_flat, d, 0.0, no_mask_proto
    )
    dist_proto_sg = _pairwise_dist_matrix(
        emb_f32, emb_sq, teacher_proto_stu_flat, d, 0.0, no_mask_proto
    )
    # Labeled anchors update present class barycenters; unlabeled rows treat prototypes as fixed
    # teacher anchors so imbalanced pseudo-labels cannot drag a prototype via negative repulsion.
    dist_proto = jnp.where(is_labeled[:, None, None], dist_proto_live, dist_proto_sg)
    dist_matrix = jnp.concatenate([dist_inst, dist_proto], axis=-1)  # (N, M, N + C*K)

    # Tri-modal + posterior gated pseudo-label attachment on clean/weak teacher views.
    eff_teacher_emb = (
        jax.lax.stop_gradient(teacher_emb.astype(jnp.float32))
        if teacher_emb is not None
        else jax.lax.stop_gradient(emb_f32[:, :t_views, :] if t_views > 0 else emb_f32)
    )
    tri = compute_trimodal_confidence(
        eff_teacher_emb,
        teacher_proto_sg_3d,
        mag_gate_mode=options.mag_gate_mode,
        mag_gate_z0=options.mag_gate_z0,
        mag_gate_width=options.mag_gate_width,
        mag_gate_cmax=options.mag_gate_cmax,
        tau_z=options.tau_z,
        tau_rho=options.tau_rho,
        r_capture=options.r_capture,
        tau_p=options.tau_p,
        dist_temp=options.proto_dist_temp,
        subproto_temp=options.subproto_temp,
        radial_gamma=options.radial_gamma,
        posterior_power=options.posterior_power,
        ce_mode=options.ce_mode,
        scale_normalize=options.scale_normalize,
    )
    clean_anchor = (
        jax.lax.stop_gradient(tri["mu_inst"])
        if teacher_emb is not None
        else jax.lax.stop_gradient(mu_map)
    )
    _, _lbl_anchor_dist, lbl_anchor_resp = _subproto_distances_and_responsibilities(
        clean_anchor,
        proto_sg_3d,
        dist_temp=options.proto_dist_temp,
        subproto_temp=options.subproto_temp,
        ce_mode=options.ce_mode,
        scale_normalize=options.scale_normalize,
    )  # lbl_anchor_resp: (N, C, K)

    pl_enabled = jnp.asarray(options.use_trimodal_pseudolabel, dtype=bool) & jnp.asarray(
        pseudo_active, dtype=bool
    )
    unlabeled_accept = (~is_labeled) & tri["gate_accept"] & pl_enabled
    raw_pseudo_strength = jnp.clip(
        ((~is_labeled) & tri["gate_accept"]).astype(jnp.float32)
        * tri["p_open_max"]
        * options.pseudo_weight,
        0.0,
        1.0,
    )
    pseudo_strength = jnp.where(pl_enabled, raw_pseudo_strength, 0.0)

    # 1. Instance star positive & negative weights (N, N).
    eye_n = jnp.eye(N, dtype=jnp.float32)
    pos_inst = eye_n
    neg_inst = 1.0 - eye_n
    if options.use_supcon_links:
        same_lbl_class = (
            is_labeled[:, None]
            & is_labeled[None, :]
            & (safe_labels[:, None] == safe_labels[None, :])
        )
        pos_inst = jnp.where(same_lbl_class, 1.0, pos_inst)
        # Never repel same-class labeled examples even when assigned to different sub-modes,
        # nor repel accepted pseudo-labeled samples from matching-class anchors.
        eff_cls = jnp.where(is_labeled, safe_labels, tri["pseudo_label"])
        has_cls = is_labeled | unlabeled_accept
        same_known_cls = (
            has_cls[:, None] & has_cls[None, :] & (eff_cls[:, None] == eff_cls[None, :])
        )
        neg_inst = jnp.where(same_lbl_class | same_known_cls, 0.0, neg_inst)

    # 2. Class sub-prototype positive & negative weights (N, C, K) -> (N, C*K).
    inv_k = 1.0 / float(k_sub)
    pl_cls_oh = jax.nn.one_hot(tri["pseudo_label"], C, dtype=jnp.float32)  # (N, C)

    lbl_pos_proto = (
        is_labeled[:, None, None].astype(jnp.float32)
        * lbl_cls_oh[:, :, None]
        * lbl_anchor_resp
    )
    lbl_neg_proto = (
        is_labeled[:, None, None].astype(jnp.float32)
        * (1.0 - lbl_cls_oh[:, :, None])
        * inv_k
    )

    pl_pos_proto = (
        pseudo_strength[:, None, None]
        * pl_cls_oh[:, :, None]
        * tri["subproto_resp"]
    )
    pl_neg_proto = (
        pseudo_strength[:, None, None]
        * (1.0 - pl_cls_oh[:, :, None])
        * inv_k
    )

    pos_proto = (lbl_pos_proto + pl_pos_proto).reshape(N, k_proto)
    neg_proto = jnp.broadcast_to(
        lbl_neg_proto + pl_neg_proto, (N, C, k_sub)
    ).reshape(N, k_proto)

    pos_3d = jnp.broadcast_to(
        jax.lax.stop_gradient(jnp.concatenate([pos_inst, pos_proto], axis=1))[:, None, :],
        (N, M, N + k_proto),
    )
    neg_3d = jnp.broadcast_to(
        jax.lax.stop_gradient(jnp.concatenate([neg_inst, neg_proto], axis=1))[:, None, :],
        (N, M, N + k_proto),
    )

    # Student-t kernel + K-invariant decoupled BCE: matches 1/(N+C) exactly when C <= N across
    # all K >= 1, while capping c_eff = min(C, N) so unlabeled instance-star stays O(1) at C = 1000.
    student_lp = -ALPHA * jnp.log1p(dist_matrix / ALPHA)
    u_denom = jnp.mean(view_uncertainty) + 1e-8
    uncertainty_w = jax.lax.stop_gradient(view_uncertainty / u_denom)  # (N, M, 1)
    star_bce = _weighted_star_bce(
        student_lp, pos_3d, neg_3d, mode=options.ssl_bce_mode
    )
    loss_star_inst = jnp.sum(star_bce[:, :, :N] * uncertainty_w) / float(N * M * N)
    loss_star_proto = jnp.sum(star_bce[:, :, N:] * uncertainty_w) / float(
        N * M * max(C, 1)
    )
    c_eff = float(min(max(C, 1), N))
    w_star_inst = float(N) / float(N + c_eff)
    w_star_proto = c_eff / float(N + c_eff)
    loss_star = w_star_inst * loss_star_inst + w_star_proto * loss_star_proto

    # Active class mask: classes with labeled or accepted pseudo-labeled anchors in this batch.
    ref_sq = jax.lax.stop_gradient(_prototype_ref_sq(proto_3d))
    em_unlbl_scale = max(float(options.proto_em_unlabeled_scale), 0.0)
    em_sample_w = is_labeled.astype(jnp.float32) + em_unlbl_scale * jax.lax.stop_gradient(
        pseudo_strength
    )
    em_target_oh = jnp.where(is_labeled[:, None], lbl_cls_oh, pl_cls_oh)  # (N, C)
    em_resp = jnp.where(
        is_labeled[:, None, None],
        jax.lax.stop_gradient(lbl_anchor_resp),
        jax.lax.stop_gradient(tri["subproto_resp"]),
    )  # (N, C, K)
    em_weights = jax.lax.stop_gradient(
        em_sample_w[:, None, None] * em_target_oh[:, :, None] * em_resp
    )
    em_cls_mask = jnp.sum(em_weights, axis=(0, 2)) > 0.0
    active_cls_mask = has_labeled & (present_cls_mask | em_cls_mask)
    active_cls_f = active_cls_mask.astype(jnp.float32)
    active_cls_cnt = jnp.maximum(jnp.sum(active_cls_f), 1.0)
    proto_bary_active = jnp.where(
        active_cls_mask[:, None, None],
        proto_bary_all,
        jax.lax.stop_gradient(proto_bary_all),
    )
    proto_resid_active = jnp.where(
        active_cls_mask[:, None, None],
        proto_resid_all,
        jax.lax.stop_gradient(proto_resid_all),
    )
    proto_reg_3d = proto_bary_active + proto_resid_active

    # Radial log barrier on embeddings + active class sub-prototypes (collapse-free & norm-bounded).
    T_m = jax.lax.stop_gradient(view_noise + 1e-8)
    loss_center = jnp.mean(uncertainty_w * jnp.log1p(emb_sq / (1.0 + T_m)))
    proto_sq = jnp.mean(jnp.square(proto_reg_3d), axis=-1)  # (C, K)
    loss_proto_barrier = jnp.where(
        has_labeled,
        jnp.sum(jnp.mean(jnp.log1p(proto_sq), axis=-1) * active_cls_f) / active_cls_cnt,
        jnp.asarray(0.0, dtype=jnp.float32),
    )

    # Orthogonal intra-class sub-mode alignment on zero-mean residuals proto_resid_active:
    # Bayesian MAP update with prior pseudo-count tau_em=1.0 at current residuals prevents
    # single-anchor mini-batches (n_c = 1) from collapsing unobserved sub-modes to zero.
    if k_sub > 1:
        alpha_sub = float(np.clip(options.subproto_shrinkage, 0.0, 1.0))
        clean_delta = jax.lax.stop_gradient(
            clean_anchor[:, None, :] - proto_bary_all[:, 0, :][None, :, :]
        )  # (N, C, d)
        m_ck = jnp.sum(em_weights, axis=0)  # (C, K)
        sum_delta_ck = jnp.einsum("nck,ncd->ckd", em_weights, clean_delta)  # (C, K, d)
        tau_em = 1.0
        cur_resid_sg = jax.lax.stop_gradient(proto_resid_active)
        raw_target_delta = (alpha_sub * sum_delta_ck + tau_em * cur_resid_sg) / (
            m_ck[:, :, None] + tau_em
        )
        target_delta_ck = jax.lax.stop_gradient(
            raw_target_delta - jnp.mean(raw_target_delta, axis=1, keepdims=True)
        )
        fit_err_sq = (
            jnp.mean(jnp.square(proto_resid_active - target_delta_ck), axis=-1) / ref_sq
        )
        if prior_prototypes is not None:
            prior_3d = jax.lax.stop_gradient(
                _as_3d_prototypes(prior_prototypes.astype(jnp.float32))
            )
            prior_resid = prior_3d - jnp.mean(prior_3d, axis=1, keepdims=True)
            tether_err_sq = (
                jnp.mean(jnp.square(proto_resid_active - prior_resid), axis=-1) / ref_sq
            )
        else:
            tether_err_sq = jnp.mean(jnp.square(proto_resid_active), axis=-1) / ref_sq
        raw_proto_em = jnp.sum(
            (m_ck + tau_em) * fit_err_sq * active_cls_f[:, None]
        ) / (active_cls_cnt * float(k_sub))
        raw_proto_tether = jnp.sum(tether_err_sq * active_cls_f[:, None]) / (
            active_cls_cnt * float(k_sub)
        )

        p_norm_sq = jnp.mean(jnp.square(proto_reg_3d), axis=-1)  # (C, K)
        p_dot = jnp.einsum("ckd,cjd->ckj", proto_reg_3d, proto_reg_3d) / d  # (C, K, K)
        sub_pair_dist = jnp.maximum(
            p_norm_sq[:, :, None] + p_norm_sq[:, None, :] - 2.0 * p_dot, 0.0
        ) / ref_sq
        off_diag = ~jnp.eye(k_sub, dtype=bool)[None, :, :]
        sigma_sq = max(float(options.proto_div_sigma_sq), 1e-4)
        hinge = jnp.maximum(0.0, 1.0 - sub_pair_dist / sigma_sq)
        div_terms = jnp.where(off_diag, jnp.square(hinge), 0.0)
        raw_proto_div = jnp.sum(div_terms * active_cls_f[:, None, None]) / (
            active_cls_cnt * float(k_sub * (k_sub - 1))
        )
        all_p_norm_sq = jnp.mean(jnp.square(proto_sg_3d), axis=-1)
        all_p_dot = jnp.einsum("ckd,cjd->ckj", proto_sg_3d, proto_sg_3d) / d
        all_pair_dist = jnp.maximum(
            all_p_norm_sq[:, :, None] + all_p_norm_sq[:, None, :] - 2.0 * all_p_dot, 0.0
        ) / ref_sq
        subproto_spread_mean = jnp.sum(
            jnp.where(off_diag, all_pair_dist, 0.0)
        ) / float(C * k_sub * (k_sub - 1))
        loss_proto_em = jnp.where(
            has_labeled,
            raw_proto_em,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        loss_proto_div = jnp.where(
            has_labeled,
            raw_proto_div,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
        loss_proto_tether = jnp.where(
            has_labeled,
            raw_proto_tether,
            jnp.asarray(0.0, dtype=jnp.float32),
        )
    else:
        subproto_spread_mean = jnp.asarray(0.0, dtype=jnp.float32)
        loss_proto_em = jnp.asarray(0.0, dtype=jnp.float32)
        loss_proto_div = jnp.asarray(0.0, dtype=jnp.float32)
        loss_proto_tether = jnp.asarray(0.0, dtype=jnp.float32)

    # Discriminative Euclidean multi-prototype CE on labeled views:
    # Translates active class barycenters rigidly while contracting student crops toward
    # bary + student_submode_scale * resid (inducing neural collapse of intra-class nuisance).
    proto_stu_sup = proto_bary_active + stu_sub_scale * jax.lax.stop_gradient(
        proto_resid_all
    )
    _, sup_sub_dist, sup_sub_resp = _subproto_distances_and_responsibilities(
        emb_f32,
        proto_stu_sup,
        dist_temp=options.proto_dist_temp,
        subproto_temp=options.subproto_temp,
        ce_mode=options.ce_mode,
        scale_normalize=options.scale_normalize,
    )
    anchored_sup_resp = jnp.where(
        lbl_cls_oh[:, None, :, None] > 0.5,
        jax.lax.stop_gradient(lbl_anchor_resp)[:, None, :, :],
        jax.lax.stop_gradient(sup_sub_resp),
    )
    proto_logits = -options.proto_dist_temp * jnp.sum(
        anchored_sup_resp * sup_sub_dist, axis=-1
    )  # (N, M, C)
    lbl_2d = jnp.broadcast_to(safe_labels[:, None], (N, M))
    if options.ce_mode == "barron":
        sup_ce_per_view = barron_cross_entropy(proto_logits, lbl_2d)
    else:
        sup_ce_per_view = optax.softmax_cross_entropy_with_integer_labels(
            proto_logits, lbl_2d
        )
    lbl_mask_2d = jnp.broadcast_to(is_labeled[:, None].astype(jnp.float32), (N, M))
    lbl_denom = jnp.maximum(jnp.sum(lbl_mask_2d), 1.0)
    loss_sup_ce = jnp.where(
        has_labeled,
        jnp.sum(sup_ce_per_view * lbl_mask_2d) / lbl_denom,
        jnp.asarray(0.0, dtype=jnp.float32),
    )

    # Confidence-weighted discriminative prototype CE on student views with teacher-anchored
    # target sub-mode responsibilities and contracted intra-class student targets.
    if t_views > 0:
        student_emb = emb_f32[:, t_views:, :]
    elif M > 1:
        student_emb = emb_f32[:, 1:, :]
    else:
        student_emb = emb_f32
    proto_stu_pl = t_bary + stu_sub_scale * t_resid
    _, stu_sub_dist, stu_sub_resp = _subproto_distances_and_responsibilities(
        student_emb,
        proto_stu_pl,
        dist_temp=options.proto_dist_temp,
        subproto_temp=options.subproto_temp,
        ce_mode=options.ce_mode,
        scale_normalize=options.scale_normalize,
    )
    anchored_stu_resp = jnp.where(
        pl_cls_oh[:, None, :, None] > 0.5,
        jax.lax.stop_gradient(tri["subproto_resp"])[:, None, :, :],
        jax.lax.stop_gradient(stu_sub_resp),
    )
    student_logits = -options.proto_dist_temp * jnp.sum(
        anchored_stu_resp * stu_sub_dist, axis=-1
    )
    n_student_views = student_emb.shape[1]
    pl_targets_2d = jnp.broadcast_to(
        jax.lax.stop_gradient(tri["pseudo_label"])[:, None], (N, n_student_views)
    )
    pl_weights_2d = jnp.broadcast_to(
        jax.lax.stop_gradient(pseudo_strength)[:, None], (N, n_student_views)
    )
    if options.ce_mode == "barron":
        pl_ce_per_view = barron_cross_entropy(student_logits, pl_targets_2d)
    else:
        pl_ce_per_view = optax.softmax_cross_entropy_with_integer_labels(
            student_logits, pl_targets_2d
        )
    unlabeled_views = jnp.maximum(
        jnp.sum((~is_labeled).astype(jnp.float32)) * n_student_views, 1.0
    )
    loss_pseudo_ce = jnp.where(
        pl_enabled,
        jnp.sum(pl_ce_per_view * pl_weights_2d) / unlabeled_views,
        jnp.asarray(0.0, dtype=jnp.float32),
    )

    total_loss = (
        options.star_loss_weight * loss_star
        + options.center_loss_weight * loss_center
        + options.proto_barrier_weight * loss_proto_barrier
        + options.proto_div_weight * loss_proto_div
        + options.proto_tether_weight * loss_proto_tether
        + options.proto_em_weight * loss_proto_em
        + options.sup_ce_weight * loss_sup_ce
        + options.pseudo_ce_weight * loss_pseudo_ce
    )

    unlabeled_count = jnp.maximum(jnp.sum((~is_labeled).astype(jnp.float32)), 1.0)
    raw_accept_rate = (
        jnp.sum(((~is_labeled) & tri["gate_accept"]).astype(jnp.float32)) / unlabeled_count
    )
    accept_rate = jnp.where(
        pl_enabled, raw_accept_rate, jnp.asarray(0.0, dtype=jnp.float32)
    )

    metrics = {
        "loss_total": total_loss,
        "loss_star": loss_star,
        "loss_center": loss_center,
        "loss_sup_ce": loss_sup_ce,
        "loss_pseudo_ce": loss_pseudo_ce,
        "loss_proto_barrier": loss_proto_barrier,
        "loss_proto_div": loss_proto_div,
        "loss_proto_tether": loss_proto_tether,
        "loss_proto_em": loss_proto_em,
        "subproto_spread_mean": subproto_spread_mean,
        "c_mag_mean": jnp.mean(c_mag),
        "rho_mean": jnp.mean(snr),
        "z_mean": jnp.mean(emb_sq),
        "z_rel_mean": jnp.mean(tri["z_mean"]),
        "p_max_mean": jnp.mean(tri["p_max"]),
        "proto_norm_mean": jnp.mean(
            jnp.sqrt(jnp.sum(jnp.square(proto_3d), axis=-1) + 1e-8)
        ),
        "pseudo_accept_rate": accept_rate,
        "tri_gate_pass_rate": raw_accept_rate,
        "min_proto_dist_mean": jnp.mean(tri["min_proto_dist"]),
    }
    return total_loss, metrics


def compute_fixmatch_loss(
    logits: jax.Array,
    labels: jax.Array,
    *,
    confidence_threshold: float = 0.95,
    unsup_weight: float = 1.0,
    ce_mode: str = "barron",
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Softmax-threshold FixMatch loss on multi-view classifier logits ``(N, M, C)``.

    View ``m=0`` acts as the weak teacher view; views ``m >= 1`` act as strong student views.
    Labeled samples (``labels >= 0``) receive supervised CE across all views.
    Unlabeled samples (``labels < 0``) receive pseudo-label CE on ``m >= 1`` iff
    $\\max_c P(c | \\mathbf{x}_{n,0}) \\ge \\tau$.
    """
    logits_f32 = logits.astype(jnp.float32)
    N, M, C = logits_f32.shape
    is_labeled = labels >= 0
    safe_labels = jnp.clip(labels, 0, C - 1)

    lbl_2d = jnp.broadcast_to(safe_labels[:, None], (N, M))
    if ce_mode == "barron":
        ce_all = barron_cross_entropy(logits_f32, lbl_2d)
        weak_probs = barron_softmax(jax.lax.stop_gradient(logits_f32[:, 0, :]), axis=-1)
    else:
        ce_all = optax.softmax_cross_entropy_with_integer_labels(logits_f32, lbl_2d)
        weak_probs = jax.nn.softmax(jax.lax.stop_gradient(logits_f32[:, 0, :]), axis=-1)

    lbl_mask_2d = jnp.broadcast_to(is_labeled[:, None].astype(jnp.float32), (N, M))
    loss_sup = jnp.sum(ce_all * lbl_mask_2d) / jnp.maximum(jnp.sum(lbl_mask_2d), 1.0)

    max_prob = jnp.max(weak_probs, axis=-1)  # (N,)
    pseudo_y = jnp.argmax(weak_probs, axis=-1).astype(jnp.int32)  # (N,)
    accept_unlabeled = (~is_labeled) & (max_prob >= confidence_threshold)  # (N,)

    if M > 1:
        strong_logits = logits_f32[:, 1:, :]
        pseudo_2d = jnp.broadcast_to(pseudo_y[:, None], (N, M - 1))
        if ce_mode == "barron":
            ce_unsup = barron_cross_entropy(strong_logits, pseudo_2d)
        else:
            ce_unsup = optax.softmax_cross_entropy_with_integer_labels(
                strong_logits, pseudo_2d
            )
        unsup_mask = jnp.broadcast_to(
            accept_unlabeled[:, None].astype(jnp.float32), (N, M - 1)
        )
        unlabeled_total = jnp.maximum(
            jnp.sum((~is_labeled).astype(jnp.float32)) * (M - 1), 1.0
        )
        loss_unsup = jnp.sum(ce_unsup * unsup_mask) / unlabeled_total
    else:
        loss_unsup = jnp.asarray(0.0, dtype=jnp.float32)

    total = loss_sup + unsup_weight * loss_unsup
    unlabeled_n = jnp.maximum(jnp.sum((~is_labeled).astype(jnp.float32)), 1.0)
    accept_rate = jnp.sum(accept_unlabeled.astype(jnp.float32)) / unlabeled_n
    return total, {
        "loss_total": total,
        "loss_sup": loss_sup,
        "loss_unsup": loss_unsup,
        "max_prob_mean": jnp.mean(max_prob),
        "pseudo_accept_rate": accept_rate,
    }


def auroc_and_fpr95(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute exact AUROC (ID=1 vs OOD=0) and OOD FPR at 95% ID TPR."""
    id_s = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_s = np.asarray(ood_scores, dtype=np.float64).ravel()
    if id_s.size == 0 or ood_s.size == 0:
        return {"auroc": float("nan"), "fpr95": float("nan")}

    scores = np.concatenate([id_s, ood_s], axis=0)
    labels = np.concatenate([np.ones_like(id_s), np.zeros_like(ood_s)], axis=0)
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]

    # Average ranks for ties (Mann-Whitney U statistic -> exact AUROC).
    n = scores.size
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    pos_ranks_sum = np.sum(ranks[sorted_labels == 1.0])
    n_pos = float(id_s.size)
    n_neg = float(ood_s.size)
    auroc = (pos_ranks_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)

    # Threshold where at least 95% of ID samples have score >= thresh (5th percentile of ID).
    thresh_95 = float(np.percentile(id_s, 5.0))
    fpr95 = float(np.mean(ood_s >= thresh_95))
    return {"auroc": float(auroc), "fpr95": fpr95, "thresh_95": thresh_95}
