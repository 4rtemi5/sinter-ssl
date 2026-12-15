# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

import os

import jax
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from tqdm import tqdm

from .metric_utils import pca_transform


def plot_pca_embs(embeddings, labels, class_names, output_dir, animate=False, label_prefix=""):
    # Apply PCA to the test embeddings
    if embeddings.shape[-1] != 3:
        with jax.default_device(jax.devices("cpu")[0]):
            test_embeddings_pca = pca_transform(embeddings, dims=3)
    else:
        test_embeddings_pca = embeddings

    test_embeddings_pca = np.array(test_embeddings_pca)
    labels = np.array(labels)
    if test_embeddings_pca.shape[1] < 3:
        pad = np.zeros(
            (test_embeddings_pca.shape[0], 3 - test_embeddings_pca.shape[1]),
            dtype=test_embeddings_pca.dtype,
        )
        test_embeddings_pca = np.concatenate([test_embeddings_pca, pad], axis=1)

    # Prepare data for plotting
    x = test_embeddings_pca[:, 0]
    y = test_embeddings_pca[:, 1]
    z = test_embeddings_pca[:, 2]

    # Get unique labels
    unique_labels = np.unique(labels)

    # Get colormap
    cmap = plt.get_cmap("tab10" if len(unique_labels) <= 10 else "tab20")
    cmap_n = max(1, getattr(cmap, "N", 10))

    os.makedirs(output_dir, exist_ok=True)
    fig = plt.figure(figsize=(12, 10))
    try:
        ax = fig.add_subplot(111, projection="3d")

        for idx, label_val in enumerate(unique_labels):
            mask = labels == label_val
            lbl_int = int(label_val)
            lbl_name = (
                class_names[lbl_int]
                if (class_names and 0 <= lbl_int < len(class_names))
                else str(lbl_int)
            )
            ax.scatter(
                x[mask],
                y[mask],
                z[mask],
                color=cmap(idx % cmap_n),
                label=lbl_name,
                marker="o",
                s=10,
            )

        ax.set_xlabel("Principal Component 1")
        ax.set_ylabel("Principal Component 2")
        ax.set_zlabel("Principal Component 3")
        ax.set_title("3D PCA of Test Embeddings, Colored by Class")

        if 0 < len(unique_labels) <= 20:
            ax.legend(title="Classes", loc="center left", bbox_to_anchor=(1.05, 0.5))

        plt.savefig(os.path.join(output_dir, f"{label_prefix}_pca_plot.png"))
        if animate:
            animate_3d_plot(
                fig,
                ax,
                filename=os.path.join(output_dir, f"{label_prefix}_pca_rotation.mp4"),
            )
    finally:
        plt.close(fig)


def plot_pca_subset_snapshot(
    embeddings,
    labels,
    out_png_path: str,
    *,
    max_classes: int = 10,
    max_points_per_class: int = 80,
    seed: int = 42,
    title: str = "3D PCA Embedding Snapshot",
    class_names=None,
) -> str | None:
    """Render a zero-leakage, bounded-RAM 3D PCA scatter PNG on a deterministic class subset.

    Uses ``Figure`` + ``FigureCanvasAgg`` directly (bypassing ``pyplot``'s global figure
    registry) so repeated calls over hundreds of epochs retain zero host RAM.
    """
    embs_np = np.asarray(embeddings, dtype=np.float32)
    lbls_np = np.asarray(labels, dtype=np.int64).reshape(-1)
    if embs_np.ndim != 2 or embs_np.shape[0] < 2 or embs_np.shape[1] < 1:
        return None
    if lbls_np.shape[0] != embs_np.shape[0]:
        return None

    valid_mask = lbls_np >= 0
    if not np.any(valid_mask):
        return None
    uniq = np.unique(lbls_np[valid_mask])
    if uniq.size == 0:
        return None

    if uniq.size > max_classes:
        pick_idx = np.linspace(0, uniq.size - 1, max(1, int(max_classes)), dtype=int)
        chosen_classes = uniq[np.unique(pick_idx)]
    else:
        chosen_classes = uniq

    rng = np.random.default_rng(int(seed))
    sel_indices = []
    for cls_id in chosen_classes:
        cls_idx = np.flatnonzero(lbls_np == cls_id)
        if cls_idx.size > max_points_per_class:
            cls_idx = np.sort(
                rng.choice(cls_idx, size=int(max_points_per_class), replace=False)
            )
        sel_indices.append(cls_idx)
    if not sel_indices:
        return None
    flat_sel = np.concatenate(sel_indices, axis=0)
    if flat_sel.size < 2:
        return None

    sub_x = np.asarray(embs_np[flat_sel], dtype=np.float64)
    sub_y = lbls_np[flat_sel]
    if not np.all(np.isfinite(sub_x)):
        sub_x = np.nan_to_num(sub_x, nan=0.0, posinf=0.0, neginf=0.0)

    centered = sub_x - np.mean(sub_x, axis=0, keepdims=True)
    _u, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    k_pca = min(3, vt.shape[0])
    comps = vt[:k_pca].copy()
    for r in range(k_pca):
        dom = int(np.argmax(np.abs(comps[r])))
        if comps[r, dom] < 0.0:
            comps[r] = -comps[r]
    proj = centered @ comps.T
    if proj.shape[1] < 3:
        proj = np.concatenate(
            [proj, np.zeros((proj.shape[0], 3 - proj.shape[1]), dtype=np.float64)],
            axis=1,
        )

    tot_var = float(np.sum(np.square(s_vals)))
    evr = (
        np.square(s_vals[:k_pca]) / tot_var
        if tot_var > 1e-12
        else np.zeros((k_pca,), dtype=np.float64)
    )
    evr_pad = np.zeros((3,), dtype=np.float64)
    evr_pad[: len(evr)] = evr

    os.makedirs(os.path.dirname(os.path.abspath(out_png_path)), exist_ok=True)
    fig = Figure(figsize=(8.5, 6.8), dpi=110)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, projection="3d")
    cmap = plt.get_cmap("tab10" if len(chosen_classes) <= 10 else "tab20")
    cmap_n = max(1, getattr(cmap, "N", 10))

    for i, cls_id in enumerate(chosen_classes):
        m = sub_y == cls_id
        c_int = int(cls_id)
        cname = (
            str(class_names[c_int])
            if (class_names and 0 <= c_int < len(class_names))
            else f"cls {c_int}"
        )
        ax.scatter(
            proj[m, 0],
            proj[m, 1],
            proj[m, 2],
            color=cmap(i % cmap_n),
            label=cname,
            s=14,
            alpha=0.82,
        )

    ax.set_xlabel(f"PC1 ({100.0 * evr_pad[0]:.1f}%)")
    ax.set_ylabel(f"PC2 ({100.0 * evr_pad[1]:.1f}%)")
    ax.set_zlabel(f"PC3 ({100.0 * evr_pad[2]:.1f}%)")
    ax.set_title(title, fontsize=10.5)
    if len(chosen_classes) <= 20:
        ax.legend(
            title="Subset Classes",
            loc="center left",
            bbox_to_anchor=(1.04, 0.5),
            fontsize=8,
        )
    fig.tight_layout()
    tmp_out = f"{out_png_path}.tmp.png"
    fig.savefig(tmp_out, format="png", bbox_inches="tight")
    os.replace(tmp_out, out_png_path)
    fig.clear()
    del fig, ax
    return out_png_path


def animate_3d_plot(fig, ax, filename="pca_rotation.mp4", frames=120):
    """
    Animates a 3D scatter plot by rotating it 360 degrees around the vertical axis
    and saves it as an MP4 file.

    Note: This requires 'ffmpeg' to be installed on your system.
        You can install it with: `conda install -c conda-forge ffmpeg`
        or `sudo apt-get install ffmpeg`.

    Args:
        fig: The matplotlib figure object.
        ax: The 3D axes object of the plot.
        filename: The name of the output MP4 file.
        frames: The number of frames in the animation, controlling speed and smoothness.
    """

    print(f"Saving 3D rotation animation to {filename}...")
    with tqdm(total=frames, desc="Animating") as pbar:

        def update(frame):
            pbar.update(1)
            # Update the azimuth angle for rotation
            ax.view_init(elev=10.0, azim=frame * (360.0 / frames))
            return (fig,)

        # Create the animation
        anim = FuncAnimation(fig, update, frames=frames, blit=False)

        # Save the animation as an MP4 file
        anim.save(
            filename,
            writer="ffmpeg",
            fps=15,
            dpi=150,
        )
    print(f"Animation successfully saved to {filename}")
