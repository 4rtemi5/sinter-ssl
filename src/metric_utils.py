# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

import jax
import jax.numpy as jnp
import numpy as np


def get_dists(x, y):
    """Calculates squared Euclidean distances between two sets of points."""
    x_sq = jnp.sum(jnp.square(x), axis=1, keepdims=True)
    y_sq = jnp.sum(jnp.square(y), axis=1, keepdims=True)
    xy = jnp.dot(x, y.T)
    r_sq = x_sq - 2 * xy + y_sq.T
    return r_sq


def calculate_knn_accuracies(
    embeddings1,
    embeddings2,
    labels1,
    labels2=None,
    num_classes=10,
    ks=(1,),
    efficient=False,
    use_confidence_scale=False,
    chunk_size=1000,
    metric="euclidean",
    weighting="uniform",
    temperature=0.07,
    db_chunk_size=0,
):
    """Calculate k-NN accuracies for multiple ``k`` values in a single distance pass.

    Computes ``jax.lax.top_k`` once per query chunk on the accelerator (automatically
    tiling large galleries into ``<= 1.5 GB`` GPU blocks and merging exact top-``k``
    neighbors across tiles) and performs incremental chunked vote accumulation on
    CPU (``<40 MB`` peak host RAM for ImageNet-1k ``50k x 300 x 1000``).
    """
    del efficient  # Kept in signature for API compatibility.
    ks_list = [int(k) for k in ks]
    if not ks_list:
        return {}
    if any(k < 1 for k in ks_list):
        raise ValueError(f"All k values in ks must be >= 1, got {ks_list}.")
    if metric not in ("euclidean", "cosine"):
        raise ValueError(f"metric must be 'euclidean' or 'cosine', got {metric!r}.")
    if weighting not in ("uniform", "temperature", "student_t", "distance"):
        raise ValueError(
            "weighting must be one of ('uniform', 'temperature', 'student_t', 'distance'), "
            f"got {weighting!r}."
        )
    temp_val = float(temperature)
    if weighting in ("temperature", "student_t") and temp_val <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")

    cpu_dev = jax.devices("cpu")[0]
    if labels2 is None:
        labels2 = labels1
        mask_diagonal = True
    else:
        mask_diagonal = False

    N = int(embeddings1.shape[0])
    db_n = int(embeddings2.shape[0])
    dim = max(1, int(embeddings1.shape[1]))
    num_classes = int(num_classes)
    if N == 0 or db_n == 0 or num_classes <= 0:
        zero = jax.device_put(jnp.zeros((), dtype=jnp.float32), cpu_dev)
        return {k: zero for k in ks_list}

    max_db_k = max(1, db_n - 1) if (mask_diagonal and db_n > 1) else max(1, db_n)
    k_eff_map = {k: min(k, max_db_k) for k in ks_list}
    unique_k_effs = sorted(set(k_eff_map.values()))
    k_max = unique_k_effs[-1]

    raw_d = int(embeddings1.shape[1])
    chunk_size = max(1, int(chunk_size))
    num_chunks = (N + chunk_size - 1) // chunk_size
    pad_size = num_chunks * chunk_size - N

    def _query_chunk_host(c_idx: int) -> np.ndarray:
        s_q = c_idx * chunk_size
        e_q = min(N, s_q + chunk_size)
        blk_q = np.ascontiguousarray(embeddings1[s_q:e_q], dtype=np.float32)
        if e_q - s_q < chunk_size:
            blk_q = np.pad(blk_q, ((0, chunk_size - (e_q - s_q)), (0, 0)))
        return blk_q

    accel_dev = jax.devices()[0]
    if use_confidence_scale:
        eff_db_chunk = db_n
    elif int(db_chunk_size) > 0:
        eff_db_chunk = max(int(k_max), int(db_chunk_size))
    else:
        tile_budget = 1_536_000_000 if accel_dev.platform != "cpu" else 512_000_000
        auto_rows = min(131072, max(16384, int(tile_budget // max(dim * 4, 1))))
        eff_db_chunk = min(db_n, max(int(k_max), auto_rows))

    from functools import partial as _partial

    def _tile_chunk_core(q_embs, db_embs, q_start, k_tile, db_start, q_prenormed=False):
        q_rows = q_embs.shape[0]
        db_rows = db_embs.shape[0]
        q_global = q_start + jnp.arange(q_rows, dtype=jnp.int32)
        in_tile = (q_global >= db_start) & (q_global < db_start + db_rows)
        local_col = jnp.clip(q_global - db_start, 0, max(0, db_rows - 1))

        if metric == "cosine":
            if q_prenormed:
                q_norm = q_embs
            else:
                q_f32 = q_embs.astype(jnp.float32)
                q_norm = q_f32 / jnp.maximum(
                    jnp.linalg.norm(q_f32, axis=-1, keepdims=True), 1e-8
                )
            scores = jnp.dot(q_norm, db_embs.T)
            if mask_diagonal:
                row_idx = jnp.arange(q_rows)
                cur = scores[row_idx, local_col]
                scores = scores.at[row_idx, local_col].set(
                    jnp.where(in_tile, -jnp.inf, cur)
                )
            topk_scores, topk_local = jax.lax.top_k(scores, k=k_tile)
            return topk_scores, topk_local + db_start

        r_sq = jnp.maximum(
            0.0, get_dists(q_embs.astype(jnp.float32), db_embs.astype(jnp.float32))
        )
        if use_confidence_scale:
            r = jnp.sqrt(r_sq + 1e-8)
            q_norm = jnp.linalg.norm(q_embs.astype(jnp.float32), axis=-1, keepdims=True)
            db_norms = jnp.linalg.norm(db_embs.astype(jnp.float32), axis=1)
            conf_scale = jnp.sqrt(q_norm * db_norms + 1e-8)
            conf_scale = conf_scale / jnp.mean(conf_scale, axis=-1, keepdims=True)
            r = r / conf_scale
            r_sq = jnp.square(r)
            if mask_diagonal:
                row_idx = jnp.arange(q_rows)
                r = r.at[row_idx, local_col].set(
                    jnp.where(in_tile, jnp.inf, r[row_idx, local_col])
                )
                r_sq = r_sq.at[row_idx, local_col].set(
                    jnp.where(in_tile, jnp.inf, r_sq[row_idx, local_col])
                )
            if weighting in ("temperature", "student_t"):
                neg_d_sq, topk_local = jax.lax.top_k(-r_sq / float(dim), k=k_tile)
                return neg_d_sq, topk_local + db_start
            neg_r, topk_local = jax.lax.top_k(-r, k=k_tile)
            return neg_r, topk_local + db_start

        if mask_diagonal:
            row_idx = jnp.arange(q_rows)
            r_sq = r_sq.at[row_idx, local_col].set(
                jnp.where(in_tile, jnp.inf, r_sq[row_idx, local_col])
            )

        if weighting in ("temperature", "student_t"):
            neg_d_sq, topk_local = jax.lax.top_k(-r_sq / float(dim), k=k_tile)
            return neg_d_sq, topk_local + db_start

        neg_r_sq, topk_local = jax.lax.top_k(-r_sq, k=k_tile)
        neg_r = jnp.where(
            jnp.isfinite(neg_r_sq),
            -jnp.sqrt(jnp.maximum(0.0, -neg_r_sq) + 1e-8),
            -jnp.inf,
        )
        return neg_r, topk_local + db_start

    @_partial(jax.jit, static_argnums=(3,))
    def process_tile_chunk(q_embs, db_embs, q_start, k_tile, db_start):
        return _tile_chunk_core(
            q_embs, db_embs, q_start, k_tile, db_start, q_prenormed=False
        )

    @_partial(jax.jit, static_argnums=(3, 5))
    def _scan_full_tile(q_all, db_embs, q_starts, k_tile, db_start, q_prenormed):
        def _body(_, item):
            q_c, qs_c = item
            return None, _tile_chunk_core(
                q_c, db_embs, qs_c, k_tile, db_start, q_prenormed=q_prenormed
            )

        _, (scr_chunks, idx_chunks) = jax.lax.scan(_body, None, (q_all, q_starts))
        return scr_chunks.reshape(-1, k_tile)[:N], idx_chunks.reshape(-1, k_tile)[:N]

    @_partial(jax.jit, static_argnums=(4,))
    def _merge_topk_dev(best_scr, best_idx, tile_scr, tile_idx, k_keep):
        cat_scr = jnp.concatenate([best_scr, tile_scr], axis=1)
        cat_idx = jnp.concatenate([best_idx, tile_idx], axis=1)
        neg_key = jnp.where(jnp.isnan(cat_scr), jnp.inf, -cat_scr)
        neg_sorted, idx_sorted = jax.lax.sort((neg_key, cat_idx), dimension=1, num_keys=2)
        return -neg_sorted[:, :k_keep], idx_sorted[:, :k_keep]

    @jax.jit
    def _prep_cosine_tile(tile):
        t_f32 = tile.astype(jnp.float32)
        return t_f32 / jnp.maximum(
            jnp.linalg.norm(t_f32, axis=-1, keepdims=True), 1e-8
        )

    need_scores = weighting != "uniform"
    q_bytes = int(num_chunks) * int(chunk_size) * int(dim) * 4
    q_all_dev = None
    q_starts_dev = None
    q_is_prenormed = False
    if q_bytes <= 1_500_000_000:
        try:
            if (
                pad_size == 0
                and isinstance(embeddings1, jax.Array)
                and embeddings1.dtype == jnp.float32
            ):
                q_all_dev = jax.device_put(
                    embeddings1.reshape(num_chunks, chunk_size, raw_d), accel_dev
                )
            elif (
                pad_size == 0
                and isinstance(embeddings1, np.ndarray)
                and embeddings1.dtype == np.float32
                and embeddings1.flags["C_CONTIGUOUS"]
            ):
                q_all_dev = jax.device_put(
                    embeddings1.reshape(num_chunks, chunk_size, raw_d), accel_dev
                )
            else:
                q_buf = np.zeros((num_chunks * chunk_size, raw_d), dtype=np.float32)
                q_buf[:N] = np.asarray(embeddings1, dtype=np.float32)
                q_all_dev = jax.device_put(
                    q_buf.reshape(num_chunks, chunk_size, raw_d), accel_dev
                )
                del q_buf
            if metric == "cosine":
                q_all_dev = _prep_cosine_tile(q_all_dev)
                q_is_prenormed = True
            q_starts_dev = jax.device_put(
                jnp.arange(num_chunks, dtype=jnp.int32) * int(chunk_size), accel_dev
            )
        except (RuntimeError, MemoryError, ValueError):
            q_all_dev = None
            q_starts_dev = None
            q_is_prenormed = False

    best_scores_np: np.ndarray | None = None
    best_indices_np: np.ndarray | None = None
    best_scores_dev = None
    best_indices_dev = None

    for db_s in range(0, db_n, eff_db_chunk):
        db_e = min(db_n, db_s + eff_db_chunk)
        tile_len = db_e - db_s
        k_tile = min(k_max, tile_len)
        db_slice = embeddings2[db_s:db_e]
        if isinstance(db_slice, np.ndarray) and not db_slice.flags["C_CONTIGUOUS"]:
            db_slice = np.ascontiguousarray(db_slice, dtype=np.float32)
        db_tile_gpu = jax.device_put(db_slice, accel_dev)
        del db_slice
        if metric == "cosine":
            db_tile_gpu = _prep_cosine_tile(db_tile_gpu)

        need_merge_scores = need_scores or (eff_db_chunk < db_n)
        if q_all_dev is not None and q_starts_dev is not None:
            t_scr_dev, t_idx_dev = _scan_full_tile(
                q_all_dev,
                db_tile_gpu,
                q_starts_dev,
                k_tile,
                jnp.asarray(db_s, dtype=jnp.int32),
                q_is_prenormed,
            )
            del db_tile_gpu
            if best_indices_dev is None:
                best_indices_dev = t_idx_dev
                best_scores_dev = t_scr_dev if need_merge_scores else None
            else:
                assert best_scores_dev is not None
                k_keep = min(k_max, int(best_scores_dev.shape[1]) + k_tile)
                best_scores_dev, best_indices_dev = _merge_topk_dev(
                    best_scores_dev, best_indices_dev, t_scr_dev, t_idx_dev, k_keep
                )
        else:
            tile_idx_chunks = []
            tile_scr_chunks = []
            for chunk_idx in range(num_chunks):
                q_chunk_gpu = jax.device_put(_query_chunk_host(chunk_idx), accel_dev)
                t_scr_gpu, t_idx_gpu = process_tile_chunk(
                    q_chunk_gpu,
                    db_tile_gpu,
                    jnp.asarray(chunk_idx * chunk_size, dtype=jnp.int32),
                    k_tile,
                    jnp.asarray(db_s, dtype=jnp.int32),
                )
                tile_idx_chunks.append(
                    np.asarray(jax.device_get(t_idx_gpu), dtype=np.int32)
                )
                if need_merge_scores:
                    tile_scr_chunks.append(
                        np.asarray(jax.device_get(t_scr_gpu), dtype=np.float32)
                    )
            del db_tile_gpu

            tile_idx_np = np.concatenate(tile_idx_chunks, axis=0)[:N]
            tile_scr_np = (
                np.concatenate(tile_scr_chunks, axis=0)[:N]
                if need_merge_scores
                else None
            )

            if best_indices_np is None:
                best_indices_np = tile_idx_np
                best_scores_np = tile_scr_np
            else:
                assert best_scores_np is not None and tile_scr_np is not None
                cat_scr = np.concatenate([best_scores_np, tile_scr_np], axis=1)
                cat_idx = np.concatenate([best_indices_np, tile_idx_np], axis=1)
                k_keep = min(k_max, cat_scr.shape[1])
                order = np.lexsort((cat_idx, -cat_scr))[:, :k_keep]
                rows_n = np.arange(N)[:, None]
                best_scores_np = cat_scr[rows_n, order]
                best_indices_np = cat_idx[rows_n, order]

    del q_all_dev, q_starts_dev
    if best_indices_dev is not None:
        best_indices_np = np.asarray(jax.device_get(best_indices_dev), dtype=np.int32)
        del best_indices_dev
        if best_scores_dev is not None:
            best_scores_np = np.asarray(jax.device_get(best_scores_dev), dtype=np.float32)
            del best_scores_dev

    assert best_indices_np is not None
    nn_indices_np = best_indices_np
    nn_weights_np = None
    if need_scores:
        assert best_scores_np is not None
        raw_scores = best_scores_np
        finite = np.isfinite(raw_scores)
        safe_scores = np.where(finite, raw_scores, -1e30)
        if weighting == "temperature":
            # raw_scores is cosine sim (metric='cosine') or -d_sq/dim (metric='euclidean');
            # shifting by column-0 max keeps float32 exp strictly in (0, 1] without overflow.
            anchor = safe_scores[:, :1]
            shifted = np.clip((safe_scores - anchor) / temp_val, -80.0, 0.0)
            nn_weights_np = np.where(finite, np.exp(shifted), 0.0).astype(np.float32)
        elif weighting == "student_t":
            if metric == "cosine":
                d_pos = np.maximum(0.0, 1.0 - safe_scores)
            else:
                d_pos = np.maximum(0.0, -safe_scores)
            nn_weights_np = np.where(
                finite, np.power(1.0 + d_pos / temp_val, -0.9), 0.0
            ).astype(np.float32)
        elif weighting == "distance":
            if metric == "cosine":
                dist_pos = np.maximum(1e-6, 1.0 - safe_scores)
            else:
                dist_pos = np.maximum(1e-6, -safe_scores)
            nn_weights_np = np.where(finite, 1.0 / dist_pos, 0.0).astype(np.float32)

    labels1_np = np.asarray(jax.device_get(labels1), dtype=np.int64).reshape(-1)
    labels2_np = np.asarray(jax.device_get(labels2), dtype=np.int64).reshape(-1)
    nn_labels_np = labels2_np[nn_indices_np]

    if mask_diagonal:
        in_range_l1 = (labels1_np >= 0) & (labels1_np < num_classes)
        safe_l1 = np.where(in_range_l1, labels1_np, num_classes)
        class_counts = np.bincount(safe_l1, minlength=num_classes + 1)[:num_classes]
        is_singleton_class = class_counts <= 1
        clipped_l1 = np.clip(labels1_np, 0, max(0, num_classes - 1))
        valid_mask_np = np.where(in_range_l1, ~is_singleton_class[clipped_l1], False)
    else:
        valid_mask_np = np.ones(labels1_np.shape, dtype=bool)

    num_valid_samples = float(np.sum(valid_mask_np))
    correct_sums = {ke: 0 for ke in unique_k_effs}

    vote_chunk = 4096
    for s in range(0, N, vote_chunk):
        e = min(N, s + vote_chunk)
        b = e - s
        # Extra trash column ``num_classes`` absorbs out-of-range labels (<0 or >=C)
        # identically to jax.nn.one_hot producing an all-zero row.
        counts = np.zeros(
            (b, num_classes + 1),
            dtype=np.float32 if need_scores else np.int32,
        )
        rows = np.arange(b, dtype=np.int32)[:, None]
        l1_sub = labels1_np[s:e]
        valid_sub = valid_mask_np[s:e]
        prev_k = 0
        for ke in unique_k_effs:
            lbl_slice = nn_labels_np[s:e, prev_k:ke]
            safe_lbl = np.where(
                (lbl_slice >= 0) & (lbl_slice < num_classes),
                lbl_slice,
                num_classes,
            )
            if nn_weights_np is None:
                np.add.at(counts, (rows, safe_lbl), 1)
            else:
                np.add.at(counts, (rows, safe_lbl), nn_weights_np[s:e, prev_k:ke])
            preds = np.argmax(counts[:, :num_classes], axis=1)
            correct_sums[ke] += int(np.sum((preds == l1_sub) & valid_sub))
            prev_k = ke

    with jax.default_device(cpu_dev):
        acc_by_ke = {
            ke: jnp.asarray(
                correct_sums[ke] / (num_valid_samples + 1e-10), dtype=jnp.float32
            )
            for ke in unique_k_effs
        }
    return {k: acc_by_ke[k_eff_map[k]] for k in ks_list}


def calculate_knn_accuracy(
    embeddings1,
    embeddings2,
    labels1,
    labels2=None,
    num_classes=10,
    k=1,
    efficient=False,
    use_confidence_scale=False,
    chunk_size=1000,
    metric="euclidean",
    weighting="uniform",
    temperature=0.07,
):
    """Calculate scalar k-NN accuracy using majority/weighted voting."""
    k_int = int(k)
    return calculate_knn_accuracies(
        embeddings1,
        embeddings2,
        labels1,
        labels2=labels2,
        num_classes=num_classes,
        ks=(k_int,),
        efficient=efficient,
        use_confidence_scale=use_confidence_scale,
        chunk_size=chunk_size,
        metric=metric,
        weighting=weighting,
        temperature=temperature,
    )[k_int]


def fit_unsupervised_zca_family(
    gallery_embs,
    *,
    reg: float = 0.05,
    powers: tuple[float, ...] = (1.0,),
    eps: float = 1e-6,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    """Fit ``(mu, {p: W_zca(p)})`` for multiple whitening exponents in a single pass + single ``eigh``."""
    arr = np.asarray(gallery_embs)
    if arr.ndim != 2 or arr.shape[1] < 1:
        raise ValueError(f"gallery_embs must be 2D (N, D>=1), got {arr.shape}.")
    n, d = arr.shape
    p_list = tuple(float(p) for p in powers)
    if n == 0:
        eye = np.eye(d, dtype=np.float32)
        return np.zeros((d,), dtype=np.float32), {p: eye.copy() for p in p_list}

    step = max(1, int(chunk_size))
    sum_x = np.zeros((d,), dtype=np.float64)
    for s in range(0, n, step):
        blk = np.asarray(arr[s : s + step], dtype=np.float64)
        sum_x += np.sum(blk, axis=0)
    mu = sum_x / float(n)

    if n <= 1:
        eye = np.eye(d, dtype=np.float32)
        return mu.astype(np.float32), {p: eye.copy() for p in p_list}

    cov = np.zeros((d, d), dtype=np.float64)
    for s in range(0, n, step):
        blk = np.asarray(arr[s : s + step], dtype=np.float64) - mu[None, :]
        cov += blk.T @ blk
    cov /= float(n - 1)

    tr = float(np.trace(cov))
    if not np.isfinite(tr) or tr <= 1e-12 * d:
        eye = np.eye(d, dtype=np.float32)
        return mu.astype(np.float32), {p: eye.copy() for p in p_list}

    lam = float(np.clip(reg, 0.0, 1.0))
    iso_var = tr / float(d)
    cov_reg = (1.0 - lam) * cov + lam * iso_var * np.eye(d, dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(cov_reg)
    eig_floor = max(float(eps), 1e-6 * iso_var)
    clamped = np.maximum(eigvals, eig_floor)
    emp_eig = (float(n - 1) / float(n)) * np.sum(eigvecs * (cov @ eigvecs), axis=0)

    w_map: dict[float, np.ndarray] = {}
    for p in p_list:
        inv_pow = np.power(clamped, -0.5 * p) if p != 0.0 else np.ones_like(clamped)
        w_zca = (eigvecs * inv_pow[None, :]) @ eigvecs.T
        mean_sq = float(np.mean(np.maximum(emp_eig, 0.0) * np.square(inv_pow)))
        if np.isfinite(mean_sq) and mean_sq > 1e-12:
            w_zca = w_zca / np.sqrt(mean_sq)
        w_map[p] = w_zca.astype(np.float32)

    return mu.astype(np.float32), w_map


def fit_unsupervised_zca(
    gallery_embs,
    *,
    reg: float = 0.05,
    power: float = 1.0,
    eps: float = 1e-6,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit label-free shrunk ZCA / power-ZCA whitening ``(x - mu) @ W_zca`` on a gallery."""
    p = float(power)
    mu, w_map = fit_unsupervised_zca_family(
        gallery_embs, reg=reg, powers=(p,), eps=eps, chunk_size=chunk_size
    )
    return mu, w_map[p]


def apply_linear_whitening(
    embs,
    mu: np.ndarray,
    w_mat: np.ndarray,
    *,
    chunk_size: int = 32768,
) -> np.ndarray:
    """Apply ``(embs - mu) @ w_mat`` in bounded-RAM ``float32`` chunks."""
    arr = np.asarray(embs)
    n, d = arr.shape
    out = np.empty((n, w_mat.shape[1]), dtype=np.float32)
    mu_f32 = np.asarray(mu, dtype=np.float32).reshape(1, d)
    w_f32 = np.asarray(w_mat, dtype=np.float32)
    step = max(1, int(chunk_size))
    for s in range(0, n, step):
        e = min(n, s + step)
        blk = np.asarray(arr[s:e], dtype=np.float32) - mu_f32
        out[s:e] = blk @ w_f32
    return out


@jax.jit
def _lazy_zscore_tile(raw_tile: jax.Array, mu_d: jax.Array, inv_sd_d: jax.Array) -> jax.Array:
    return (raw_tile.astype(jnp.float32) - mu_d) * inv_sd_d


@jax.jit
def _lazy_proj_tile(raw_tile: jax.Array, mu_d: jax.Array, proj_d: jax.Array) -> jax.Array:
    centered = raw_tile.astype(jnp.float32) - mu_d
    return jnp.dot(centered, proj_d, precision=jax.lax.Precision.HIGHEST)


class LazyAffineGallery:
    """Zero-host-copy gallery wrapper applying z-score or linear ZCA per tile on accelerator."""

    def __init__(
        self,
        base,
        mu: np.ndarray,
        *,
        inv_sd: np.ndarray | None = None,
        proj: np.ndarray | None = None,
    ):
        self._base = base
        out_d = int(proj.shape[1]) if proj is not None else int(base.shape[1])
        self.shape = (int(base.shape[0]), out_d)
        self._accel = jax.devices()[0]
        self._mu_d = jax.device_put(
            jnp.asarray(mu, dtype=jnp.float32).reshape(1, -1), self._accel
        )
        self._inv_sd_d = (
            jax.device_put(
                jnp.asarray(inv_sd, dtype=jnp.float32).reshape(1, -1), self._accel
            )
            if inv_sd is not None
            else None
        )
        self._proj_d = (
            jax.device_put(jnp.asarray(proj, dtype=jnp.float32), self._accel)
            if proj is not None
            else None
        )

    def __getitem__(self, sl):
        tile_np = np.ascontiguousarray(self._base[sl], dtype=np.float32)
        tile_dev = jax.device_put(tile_np, self._accel)
        del tile_np
        if self._inv_sd_d is not None:
            return _lazy_zscore_tile(tile_dev, self._mu_d, self._inv_sd_d)
        assert self._proj_d is not None
        return _lazy_proj_tile(tile_dev, self._mu_d, self._proj_d)


def pca_transform(embeddings, dims=3):
    """
    Performs PCA on the embeddings.

    Args:
        embeddings: (N, D) array of embeddings.
        dims: The number of principal components to keep.

    Returns:
        (N, dims) array of transformed embeddings.
    """
    mean = jnp.mean(embeddings, axis=0)
    centered_embeddings = embeddings - mean
    cov_matrix = jnp.cov(centered_embeddings, rowvar=False)
    eigenvalues, eigenvectors = jnp.linalg.eigh(cov_matrix)
    sorted_indices = jnp.argsort(eigenvalues)[::-1]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    top_eigenvectors = sorted_eigenvectors[:, :dims]
    transformed_embeddings = jnp.dot(centered_embeddings, top_eigenvectors)
    return transformed_embeddings


def compute_centroid(embeddings, types, n_classes):
    """Compute parameter-free Nearest-Class-Mean centroids ``(n_classes, D)``.

    Accumulates in ``float32``, ignores out-of-range/masked labels ``(<0 or >=n_classes)``,
    and fills any empty class with the global mean instead of ``0/0 = NaN``.
    """
    n_classes = int(n_classes)
    embs_f32 = jnp.asarray(embeddings, dtype=jnp.float32)
    types_i32 = jnp.asarray(types, dtype=jnp.int32).reshape(-1)
    if embs_f32.shape[0] == 0:
        return jnp.zeros((n_classes, embs_f32.shape[-1]), dtype=jnp.float32)
    valid = (types_i32 >= 0) & (types_i32 < n_classes)
    safe_types = jnp.where(valid, types_i32, n_classes)
    type_sums = jax.ops.segment_sum(
        embs_f32, safe_types, num_segments=n_classes + 1
    )[:n_classes]
    type_counts = jax.ops.segment_sum(
        valid.astype(jnp.float32), safe_types, num_segments=n_classes + 1
    )[:n_classes]
    global_mean = jnp.sum(
        jnp.where(valid[:, None], embs_f32, 0.0), axis=0, keepdims=True
    ) / jnp.maximum(jnp.sum(valid.astype(jnp.float32)), 1.0)
    centroids = jnp.where(
        type_counts[:, None] > 0.0,
        type_sums / jnp.maximum(type_counts[:, None], 1.0),
        global_mean,
    )
    return centroids


def evaluate_nearest_class_mean(
    train_embs,
    train_labels,
    test_embs,
    test_labels,
    num_classes: int,
    *,
    mode: str = "raw",
    zca_reg: float = 0.05,
    zca_power: float = 1.0,
    chunk_size: int = 4096,
) -> dict[str, float]:
    """Evaluate true parameter-free Nearest-Class-Mean (NCM) classification.

    Unlike the online centroid probe in ``src/vit.py`` (which learns a parametric
    ``head_linear`` + ``centroids`` readout), NCM forms exact empirical class
    barycenters ``mu_c = mean_{y_i=c}(phi(x_i))`` with zero learned weights:
      - ``"raw"``: Unnormalized Euclidean NCM ``argmin_c ||x - mu_c||_2^2``.
      - ``"zscore"``: Per-channel gallery z-standardized Euclidean NCM.
      - ``"l2"``: L2-normalized cosine NCM (``phi(x) = x / ||x||_2``, ``mu_c / ||mu_c||_2``).
      - ``"simpleshot"``: Centered L2-normalized NCM (Wang et al., SimpleShot:
        subtract unlabeled gallery mean, L2-normalize samples & class means).
      - ``"zca"``: Unsupervised gallery power-ZCA whitened Euclidean NCM.
    """
    num_classes = int(num_classes)
    y_tr = np.asarray(train_labels, dtype=np.int64).reshape(-1)
    y_te = np.asarray(test_labels, dtype=np.int64).reshape(-1)
    if len(y_tr) == 0 or len(y_te) == 0 or num_classes <= 0:
        return {"top1": 0.0, "top5": 0.0}

    n_tr = len(y_tr)
    d = int(train_embs.shape[1])
    step = max(1, int(chunk_size) * 8)

    if mode not in ("raw", "zscore", "l2", "simpleshot", "zca"):
        raise ValueError(
            f"Unknown NCM mode {mode!r}; expected one of ('raw', 'zscore', 'l2', 'simpleshot', 'zca')."
        )

    mu_f32: np.ndarray | None = None
    inv_sd_f32: np.ndarray | None = None
    w_zca_f32: np.ndarray | None = None
    if mode in ("zscore", "simpleshot"):
        sx = np.zeros((d,), dtype=np.float64)
        for s in range(0, n_tr, step):
            sx += np.sum(np.asarray(train_embs[s : s + step], dtype=np.float64), axis=0)
        mu64 = sx / float(n_tr)
        mu_f32 = mu64.reshape(1, d).astype(np.float32)
        if mode == "zscore":
            ssq = np.zeros((d,), dtype=np.float64)
            for s in range(0, n_tr, step):
                diff = np.asarray(train_embs[s : s + step], dtype=np.float64) - mu64[None, :]
                ssq += np.sum(np.square(diff), axis=0)
            inv_sd_f32 = (1.0 / (np.sqrt(ssq / float(n_tr)) + 1e-6)).reshape(1, d).astype(
                np.float32
            )
    elif mode == "zca":
        mu_z, w_z = fit_unsupervised_zca(train_embs, reg=zca_reg, power=zca_power)
        mu_f32 = mu_z.reshape(1, d).astype(np.float32)
        w_zca_f32 = w_z.astype(np.float32)

    def _transform_chunk(blk_raw) -> np.ndarray:
        b = np.asarray(blk_raw, dtype=np.float32)
        if mode == "raw":
            return b
        if mode == "zscore":
            assert mu_f32 is not None and inv_sd_f32 is not None
            return (b - mu_f32) * inv_sd_f32
        if mode == "l2":
            return b / np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-8)
        if mode == "simpleshot":
            assert mu_f32 is not None
            cb = b - mu_f32
            return cb / np.maximum(np.linalg.norm(cb, axis=-1, keepdims=True), 1e-8)
        assert mu_f32 is not None and w_zca_f32 is not None
        return (b - mu_f32) @ w_zca_f32

    valid_tr = (y_tr >= 0) & (y_tr < num_classes)
    present = np.bincount(
        np.where(valid_tr, y_tr, num_classes), minlength=num_classes + 1
    )[:num_classes] > 0

    # Accumulate class centroids in float64 chunks (<0.5 GB peak RAM even at 1.28M x 3072)
    sums = np.zeros((num_classes, d), dtype=np.float64)
    counts = np.zeros((num_classes,), dtype=np.float64)
    for s in range(0, n_tr, step):
        v = valid_tr[s : s + step]
        if not np.any(v):
            continue
        lbl_b = y_tr[s : s + step][v]
        emb_b = _transform_chunk(train_embs[s : s + step])[v].astype(np.float64)
        np.add.at(sums, lbl_b, emb_b)
        np.add.at(counts, lbl_b, 1.0)

    centroids = (sums / np.maximum(counts[:, None], 1.0)).astype(np.float32)
    if mode in ("l2", "simpleshot"):
        centroids = centroids / np.maximum(
            np.linalg.norm(centroids, axis=-1, keepdims=True), 1e-8
        )

    c_sq = np.sum(np.square(centroids), axis=-1)[None, :]  # (1, C)
    top1_hits = 0
    top5_hits = 0
    k5 = min(5, num_classes)
    q_step = max(1, int(chunk_size))
    for s in range(0, len(y_te), q_step):
        xb = _transform_chunk(test_embs[s : s + q_step])
        yb = y_te[s : s + q_step]
        neg_d2 = 2.0 * (xb @ centroids.T) - c_sq  # -||x||^2 cancels across classes
        if not np.all(present):
            neg_d2[:, ~present] = -np.inf
        preds = np.argmax(neg_d2, axis=-1)
        top1_hits += int(np.sum(preds == yb))
        top5_idx = np.argpartition(neg_d2, -k5, axis=-1)[:, -k5:]
        top5_hits += int(np.sum(np.any(top5_idx == yb[:, None], axis=-1)))

    n_te = float(len(y_te))
    return {"top1": top1_hits / n_te, "top5": top5_hits / n_te}

