# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

import ctypes
import gc
import os
import shutil

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # hide tensorflow INFO and WARNING logs
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
import tensorflow as tf
from datasets import Image as HFImage
from datasets import load_dataset as load_dataset_hf
from PIL import Image

tf.config.set_visible_devices([], "GPU")  # type: ignore
gpus = tf.config.experimental.list_physical_devices("GPU")  # type: ignore
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)  # type: ignore


def _bind_glibc_malloc():
    try:
        libc = ctypes.CDLL("libc.so.6")
        trim_fn = libc.malloc_trim
        trim_fn.argtypes = [ctypes.c_size_t]
        trim_fn.restype = ctypes.c_int
        try:
            mallopt_fn = libc.mallopt
            mallopt_fn.argtypes = [ctypes.c_int, ctypes.c_int]
            mallopt_fn.restype = ctypes.c_int
            # M_MMAP_THRESHOLD = -3, M_ARENA_MAX = -8 in glibc malloc.h:
            # protects standalone `python main_ssl.py` / `linear_probe_aug.py`
            # runs launched without shell-level MALLOC_ARENA_MAX exports.
            mmap_thresh = int(os.environ.get("MALLOC_MMAP_THRESHOLD_", "131072"))
            arena_max = int(os.environ.get("MALLOC_ARENA_MAX", "2"))
            if mmap_thresh > 0:
                mallopt_fn(-3, mmap_thresh)
            if arena_max > 0:
                mallopt_fn(-8, arena_max)
        except Exception:
            pass
        return trim_fn
    except Exception:
        return None


_LIBC_MALLOC_TRIM = _bind_glibc_malloc()


def drop_dataset_pagecache(cache_prefix: str | None = None) -> None:
    """Advise the Linux kernel to drop clean file-cache pages for large streamed datasets.

    Streaming 1.28M ImageNet-1k images from ``~/.cached_datasets`` + Arrow shards can
    charge 60-95 GiB of clean pagecache to the active cgroup; combined with a 24 GiB
    feature matrix and partial swap usage, ``systemd-oomd`` can misinterpret direct
    pagecache reclaim as cgroup memory pressure. ``POSIX_FADV_DONTNEED`` frees clean
    already-read pages immediately without root privileges.
    """
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return
    import glob as _glob

    patterns = []
    if cache_prefix:
        patterns.append(f"{cache_prefix}*")
    else:
        cache_root = os.path.expanduser(
            os.environ.get("SSL_DATASET_CACHE_DIR", "~/.cached_datasets")
        )
        patterns.append(os.path.join(cache_root, "ILSVRC_imagenet-1k_*"))
    patterns.append(
        os.path.expanduser("~/.cache/huggingface/datasets/ILSVRC___imagenet-1k/**/*")
    )
    fadv = os.POSIX_FADV_DONTNEED
    for pat in patterns:
        for path in _glob.glob(pat, recursive=True):
            if not os.path.isfile(path):
                continue
            try:
                fd = os.open(path, os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, fadv)
                finally:
                    os.close(fd)
            except OSError:
                pass


def trim_host_malloc() -> bool:
    """Release freed glibc heap/per-thread arena pages back to the OS."""
    gc.collect()
    if _LIBC_MALLOC_TRIM is not None:
        try:
            return bool(_LIBC_MALLOC_TRIM(0))
        except Exception:
            return False
    return False



def crop_to_bbox(x, bbox, margin=0.1, square_crop=False):
    """
    Robustly crops image to bbox with margin and boundary safety.
    Works for 3D (H,W,C) or 4D (B,H,W,C) inputs.
    Updated to handle ABSOLUTE PIXEL coordinates.
    """
    shape = tf.shape(x)
    img_h = tf.cast(shape[-3], tf.float32)
    img_w = tf.cast(shape[-2], tf.float32)

    # bbox from bentrevett/caltech-ucsd-birds-200-2011 is [xmin, ymin, xmax, ymax] in absolute pixels
    xmin, ymin, xmax, ymax = bbox[0], bbox[1], bbox[2], bbox[3]

    # Calculate box dimensions (already in pixels)
    box_h = ymax - ymin
    box_w = xmax - xmin

    if square_crop:
        if box_h > box_w:
            diff = box_h - box_w
            xmin = xmin - diff / 2.0
            xmax = xmax + diff / 2.0
            box_w = xmax - xmin
        else:
            diff = box_w - box_h
            ymin = ymin - diff / 2.0
            ymax = ymax + diff / 2.0
            box_h = ymax - ymin

    # Apply margin (margin is a percentage of the box dimension)
    ymin = ymin - (box_h * margin)
    xmin = xmin - (box_w * margin)
    ymax = ymax + (box_h * margin)
    xmax = xmax + (box_w * margin)

    # Safety: Clip absolute pixel coordinates to actual image boundaries (not 1.0)
    ymin = tf.clip_by_value(ymin, 0.0, img_h)
    xmin = tf.clip_by_value(xmin, 0.0, img_w)
    ymax = tf.clip_by_value(ymax, 0.0, img_h)
    xmax = tf.clip_by_value(xmax, 0.0, img_w)

    # Cast to integer (no need to multiply by img_h/img_w since they are already pixels)
    ymin_px = tf.cast(ymin, tf.int32)
    xmin_px = tf.cast(xmin, tf.int32)
    ymax_px = tf.cast(ymax, tf.int32)
    xmax_px = tf.cast(xmax, tf.int32)

    # Get integer image dimensions for clamping
    img_h_int = tf.cast(img_h, tf.int32)
    img_w_int = tf.cast(img_w, tf.int32)

    # --- FIX START ---
    # 1. Ensure Start is at least 0 and at most (Size - 1)
    ymin_px = tf.clip_by_value(ymin_px, 0, img_h_int - 1)
    xmin_px = tf.clip_by_value(xmin_px, 0, img_w_int - 1)

    # 2. Ensure End is at least Start + 1, and at most Size
    ymax_px = tf.clip_by_value(ymax_px, ymin_px + 1, img_h_int)
    xmax_px = tf.clip_by_value(xmax_px, xmin_px + 1, img_w_int)

    # 3. Calculate size (guaranteed to be >= 1)
    target_h = ymax_px - ymin_px
    target_w = xmax_px - xmin_px
    # --- FIX END ---

    return tf.image.crop_to_bounding_box(x, ymin_px, xmin_px, target_h, target_w)


def build_stratified_label_mask(
    labels: np.ndarray,
    label_fraction: float,
    seed: int = 42,
    min_per_class: int = 1,
) -> np.ndarray:
    """Return a deterministic class-stratified boolean mask over `labels`."""
    n = len(labels)
    if label_fraction >= 1.0:
        return np.ones(n, dtype=bool)
    if label_fraction <= 0.0:
        return np.zeros(n, dtype=bool)
    rng = np.random.default_rng(seed)
    mask = np.zeros(n, dtype=bool)
    valid = labels >= 0
    for c in np.unique(labels[valid]):
        idx = np.flatnonzero(labels == c)
        k = max(min_per_class, int(round(len(idx) * float(label_fraction))))
        k = min(k, len(idx))
        chosen = rng.choice(idx, size=k, replace=False)
        mask[chosen] = True
    return mask


def load_dataset(
    split,
    dataset,
    img_size=None,
    base_size=None,
    batch_size=64,
    augs=None,
    force_rebuild_cache=False,
    seed=42,
    center_crop=False,
    shuffle=None,
    drop_remainder=True,
    label_fraction=1.0,
    shuffle_seed=None,
    preserve_aspect_canvas=0,
    include_index=False,
    use_bbox_crop=True,
):
    if dataset == "ILSVRC/imagenet-1k" and split == "test":
        split = "validation"

    if base_size is None:
        base_size = img_size

    do_shuffle = (split == "train" and not center_crop) if shuffle is None else bool(shuffle)

    cpu_count = os.cpu_count() or 1
    num_proc = max(1, min(cpu_count // 2, 16))

    import datasets.config
    import huggingface_hub.constants

    original_ds_offline = datasets.config.HF_DATASETS_OFFLINE
    original_hub_offline = huggingface_hub.constants.HF_HUB_OFFLINE

    datasets.config.HF_DATASETS_OFFLINE = True
    huggingface_hub.constants.HF_HUB_OFFLINE = True
    try:
        ds = load_dataset_hf(
            dataset,
            split=split,
            num_proc=num_proc,
        )
    except Exception as e:
        print(
            f"\n[INFO] Offline dataset load failed ({type(e).__name__}). Falling back to online mode..."
        )
        datasets.config.HF_DATASETS_OFFLINE = original_ds_offline
        huggingface_hub.constants.HF_HUB_OFFLINE = original_hub_offline

        ds = load_dataset_hf(
            dataset,
            split=split,
            num_proc=num_proc,
        )

    img_key = "img" if "img" in ds.column_names else "image"
    label_key = "label" if "label" in ds.column_names else "fine_label"
    has_bbox = "bbox" in ds.column_names

    ds_hf = ds.cast_column(img_key, HFImage(decode=False))
    cache_shuffle_seed = int(seed) + 1

    def generator():
        _ds = ds_hf.shuffle(seed=cache_shuffle_seed) if do_shuffle else ds_hf
        for batch in _ds.iter(batch_size=batch_size):
            res = {
                "image_bytes": [x["bytes"] for x in batch[img_key]],
                "label": batch[label_key],
            }
            if has_bbox:
                res["bbox"] = batch["bbox"]
            yield res

    output_signature = {
        "image_bytes": tf.TensorSpec(shape=(None,), dtype=tf.string),
        "label": tf.TensorSpec(shape=(None,), dtype=tf.int32),
    }
    if has_bbox:
        output_signature["bbox"] = tf.TensorSpec(shape=(None, 4), dtype=tf.float32)

    ds = tf.data.Dataset.from_generator(
        generator, output_signature=output_signature
    ).unbatch()

    do_crop_to_bbox = augs is not None and augs.crop_to_bbox > 0.0
    apply_bbox = bool(has_bbox and use_bbox_crop)

    def process_fn(x):
        img = tf.io.decode_image(x["image_bytes"], channels=3, expand_animations=False)

        # Don't scale to [0,1] float32 here, keep it in uint8 scale [0, 255] for resize
        if apply_bbox:
            img = crop_to_bbox(
                img,
                x["bbox"],
                margin=0.0 if (not do_crop_to_bbox and split != "train") else 0.1,
                square_crop=not do_crop_to_bbox and split != "train",
            )

        # Resize shortest edge to base_size
        shape = tf.shape(img)
        h, w = tf.cast(shape[0], tf.float32), tf.cast(shape[1], tf.float32)
        scale = base_size / tf.minimum(h, w)
        new_h = tf.maximum(tf.cast(tf.round(h * scale), tf.int32), base_size)
        new_w = tf.maximum(tf.cast(tf.round(w * scale), tf.int32), base_size)
        img = tf.image.resize(img, [new_h, new_w], method="bilinear")

        # Cast back to uint8 to save 4x PCIe bandwidth during transfer to GPU
        img = tf.cast(tf.clip_by_value(img, 0.0, 255.0), tf.uint8)

        return {
            "images": img,
            "label": x["label"],
        }

    ds = ds.map(process_fn, num_parallel_calls=tf.data.AUTOTUNE, deterministic=True)

    import glob
    import json

    cache_root = os.path.expanduser(
        os.environ.get("SSL_DATASET_CACHE_DIR", "~/.cached_datasets")
    )
    bbox_tag = "_nobbox" if (has_bbox and not use_bbox_crop) else ""
    cache_path = os.path.join(
        cache_root, f"{dataset.replace('/', '_')}{bbox_tag}_{split}"
    )
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    meta_path = cache_path + "_meta.json"

    current_meta = {
        "base_size": base_size,
        "img_size": img_size,
    }
    if has_bbox and not use_bbox_crop:
        current_meta["use_bbox_crop"] = False

    rebuild_cache = True
    if os.path.exists(meta_path) and not force_rebuild_cache:
        try:
            with open(meta_path, "r") as f:
                old_meta = json.load(f)
            if old_meta == current_meta:
                rebuild_cache = False
        except Exception:
            pass

    if rebuild_cache:
        print(
            f"\n[WARNING] Dataset cache parameters changed or missing. Rebuilding cache at {cache_path}..."
        )
        for f in glob.glob(cache_path + "*"):
            try:
                os.remove(f)
            except OSError:
                pass
        with open(meta_path, "w") as f:
            json.dump(current_meta, f)
    else:
        print(
            f"\n[WARNING] Using existing cached dataset from {cache_path} (parameters matched)."
        )

    ds = ds.cache(cache_path)

    labels_pre_masked = False
    label_fraction = float(label_fraction)
    if split == "train" and label_fraction < 1.0:
        if label_fraction <= 0.0:
            ds = ds.map(
                lambda x: {
                    "images": x["images"],
                    "label": tf.constant(-1, dtype=tf.int32),
                },
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        else:
            labels_npy_path = cache_path + "_labels.npy"
            n_total = len(ds_hf)
            if os.path.exists(labels_npy_path) or n_total <= 200_000:
                if not os.path.exists(labels_npy_path):
                    # Exhaust ds.as_numpy_iterator() cleanly through EOF so CacheDatasetV2
                    # finalizes cache_path on disk with the exact same element ordering.
                    cached_lbls = np.asarray(
                        [int(item["label"]) for item in ds.as_numpy_iterator()],
                        dtype=np.int32,
                    )
                    try:
                        np.save(labels_npy_path, cached_lbls)
                    except OSError:
                        pass
                else:
                    cached_lbls = np.load(labels_npy_path)
                keep_mask_np = build_stratified_label_mask(
                    cached_lbls, label_fraction, seed=int(seed)
                )
                keep_mask_tf = tf.constant(keep_mask_np, dtype=tf.bool)
                mask_len = tf.constant(len(keep_mask_np), dtype=tf.int64)

                @tf.autograph.experimental.do_not_convert
                def _apply_stratified_mask(idx, x):
                    safe_idx = tf.minimum(idx, tf.maximum(mask_len - 1, 0))
                    keep = tf.logical_and(
                        idx < mask_len, tf.gather(keep_mask_tf, safe_idx)
                    )
                    lbl = tf.where(
                        keep, x["label"], tf.constant(-1, dtype=tf.int32)
                    )
                    return {"images": x["images"], "label": lbl}

                ds = ds.enumerate().map(
                    _apply_stratified_mask, num_parallel_calls=tf.data.AUTOTUNE
                )
            else:
                seed_u64 = tf.constant(np.uint64(int(seed) + 17), dtype=tf.uint64)
                thresh_u64 = tf.constant(
                    np.uint64(int(round(label_fraction * float(0x100000000)))),
                    dtype=tf.uint64,
                )

                @tf.autograph.experimental.do_not_convert
                def _apply_index_hash_mask(idx, x):
                    h = tf.bitwise.bitwise_xor(
                        tf.cast(idx, tf.uint64)
                        * tf.constant(np.uint64(0x9E3779B97F4A7C15), dtype=tf.uint64),
                        seed_u64,
                    )
                    h = tf.bitwise.bitwise_xor(
                        h,
                        tf.cast(x["label"], tf.uint64)
                        * tf.constant(np.uint64(0xBF58476D1CE4E5B9), dtype=tf.uint64),
                    )
                    h = tf.bitwise.bitwise_xor(
                        h,
                        tf.bitwise.right_shift(
                            h, tf.constant(30, dtype=tf.uint64)
                        ),
                    ) * tf.constant(np.uint64(0xBF58476D1CE4E5B9), dtype=tf.uint64)
                    h = tf.bitwise.bitwise_xor(
                        h,
                        tf.bitwise.right_shift(
                            h, tf.constant(27, dtype=tf.uint64)
                        ),
                    ) * tf.constant(np.uint64(0x94D049BB133111EB), dtype=tf.uint64)
                    h = tf.bitwise.bitwise_xor(
                        h,
                        tf.bitwise.right_shift(
                            h, tf.constant(31, dtype=tf.uint64)
                        ),
                    )
                    u32 = tf.bitwise.bitwise_and(
                        h, tf.constant(np.uint64(0xFFFFFFFF), dtype=tf.uint64)
                    )
                    keep = u32 < thresh_u64
                    lbl = tf.where(
                        keep, x["label"], tf.constant(-1, dtype=tf.int32)
                    )
                    return {"images": x["images"], "label": lbl}

                ds = ds.enumerate().map(
                    _apply_index_hash_mask, num_parallel_calls=tf.data.AUTOTUNE
                )
        labels_pre_masked = True

    if include_index:
        ds = ds.enumerate().map(
            lambda idx, x: {**x, "index": tf.cast(idx, tf.int32)},
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    if do_shuffle:
        # 50k uint8 elements is ~150MB at 32x32 but ~13GB at base_size 256;
        # override via env for large-image datasets.
        shuffle_buffer = int(os.environ.get("SSL_SHUFFLE_BUFFER", "50000"))
        eff_shuffle_seed = seed if shuffle_seed is None else int(shuffle_seed)
        ds = ds.shuffle(
            buffer_size=shuffle_buffer,
            reshuffle_each_iteration=True,
            seed=eff_shuffle_seed,
        )

    aspect_canvas = int(preserve_aspect_canvas or 0)

    def process_after_cache(x):
        img = x["images"]
        if split == "train" and not center_crop and aspect_canvas > 0:
            shape = tf.shape(img)
            raw_h, raw_w = shape[0], shape[1]
            valid_h = tf.minimum(raw_h, aspect_canvas)
            valid_w = tf.minimum(raw_w, aspect_canvas)
            img = tf.cond(
                tf.logical_or(raw_h > aspect_canvas, raw_w > aspect_canvas),
                lambda: tf.image.random_crop(img, tf.stack([valid_h, valid_w, 3])),
                lambda: img,
            )
            img = tf.image.pad_to_bounding_box(img, 0, 0, aspect_canvas, aspect_canvas)
            img.set_shape([aspect_canvas, aspect_canvas, 3])
            out = {
                "images": img,
                "label": x["label"],
                "valid_hw": tf.stack([valid_h, valid_w]),
            }
            if "index" in x:
                out["index"] = x["index"]
            return out
        if split == "train" and base_size != img_size and not center_crop:
            img = tf.image.random_crop(img, [base_size, base_size, 3])
        else:
            img = tf.image.resize_with_crop_or_pad(img, img_size, img_size)

        out = {
            "images": img,
            "label": x["label"],
        }
        if "index" in x:
            out["index"] = x["index"]
        return out

    ds = ds.map(process_after_cache, num_parallel_calls=tf.data.AUTOTUNE)

    ds = ds.batch(
        batch_size,
        drop_remainder=drop_remainder,
        num_parallel_calls=tf.data.AUTOTUNE,
    ).prefetch(tf.data.AUTOTUNE)
    ds._labels_pre_masked = labels_pre_masked
    ds._cache_prefix = cache_path
    ds._is_large_stream = dataset == "ILSVRC/imagenet-1k"
    return ds


def get_num_batches(ds, config, split):
    """
    Calculates the number of batches in a dataset.

    For shuffled training datasets, tf.data.experimental.cardinality() returns -1 (INFINITE) or -2 (UNKNOWN).
    This function manually calculates the number of batches.
    """
    count = tf.data.experimental.cardinality(ds)
    if count.numpy() < 0:
        if config.dataset == "ILSVRC/imagenet-1k":
            length = 50000 if split == "test" else 1281167
        elif (
            config.dataset == "uoft-cs/cifar10" or config.dataset == "uoft-cs/cifar100"
        ):
            length = 10000 if split == "test" else 50000
        elif config.dataset == "bentrevett/caltech-ucsd-birds-200-2011":
            length = 5794 if split == "test" else 5994
        else:
            hf_split = (
                "validation"
                if config.dataset == "ILSVRC/imagenet-1k" and split == "test"
                else split
            )
            ds_hf = load_dataset_hf(config.dataset, split=hf_split)
            length = len(ds_hf)
        return int(length // config.batch_size)
    return int(count.numpy())


def print_batch_summary(ds):
    for batch in get_np_dataset(ds.take(1)):
        for k, v in batch.items():
            if v is not None:
                print(
                    k, "\n  shape:", v.shape, "\n  min:", v.min(), "\n  max:", v.max()
                )
                if k in ["label", "batch_id"]:
                    print(v.reshape(-1))


def get_sample_batch(ds):
    sample_batch = None
    for sample_batch in get_np_dataset(ds.take(1)):
        break
    return sample_batch


def get_np_dataset(ds):
    is_large = bool(getattr(ds, "_is_large_stream", False))
    cache_pref = getattr(ds, "_cache_prefix", None)
    it = ds.as_numpy_iterator() if hasattr(ds, "as_numpy_iterator") else iter(ds)
    batch = None
    step_cnt = 0
    try:
        for batch in it:
            step_cnt += 1
            if is_large and step_cnt % 250 == 0:
                drop_dataset_pagecache(cache_pref)
            yield batch
    finally:
        batch = None
        it = None
        if is_large:
            drop_dataset_pagecache(cache_pref)
        trim_host_malloc()


def save_numpy_batch(
    image_batch,
    output_dir,
    do_unnormalize=True,
    file_format="png",
    prefix="img",
    max_save=100,
):
    """
    Saves a batch of NumPy images to a specified directory.

    Args:
        image_batch (np.ndarray): Array of shape (N, H, W, C) or (N, H, W).
                                  Values can be float (0-1) or int (0-255).
        output_dir (str): Path to the folder where images will be saved.
        file_format (str): Image format (png, jpg, jpeg). Default is 'png'.
        prefix (str): Prefix for filenames (e.g., 'img_0.png').
    """

    # 1. Ensure the output directory exists
    shutil.rmtree(output_dir, ignore_errors=True)
    os.makedirs(output_dir, exist_ok=True)

    # 2. Check input validity
    if image_batch.ndim not in [3, 4]:
        raise ValueError("Input must be 3D (N, H, W) or 4D (N, H, W, C)")

    print(f"Saving {min(max_save, len(image_batch))} images to '{output_dir}'...")

    for i, img_array in enumerate(image_batch):
        # 3. Handle Data Types
        # If the image is float, scale to 0-255 and convert to uint8
        img_array = np.array(img_array)

        if img_array.dtype.kind == "f":
            img_array = np.clip(img_array, 0.0, 1.0)
            img_array = (img_array * 255).astype(np.uint8)

        # Ensure it is uint8 if it wasn't float but perhaps int32/64
        elif img_array.dtype != np.uint8:
            img_array = img_array.astype(np.uint8)

        # 4. Handle Grayscale vs RGB
        # If (H, W, 1), squeeze to (H, W) for PIL
        if img_array.ndim == 3 and img_array.shape[-1] == 1:
            img_array = img_array.squeeze(-1)

        # 5. Save the image
        image = Image.fromarray(img_array)
        filename = f"{prefix}_{i}.{file_format}"
        file_path = os.path.join(output_dir, filename)

        image.save(file_path)

        if i == max_save - 1:
            break

    print("Done.")
