# Copyright (C) 2026 Raphael Pisoni
# SPDX-License-Identifier: AGPL-3.0-or-later
# Commercial licensing available: https://www.pisoni.ai

from functools import partial

import dm_pix as pix
import jax
import jax.numpy as jnp
import jax.scipy.ndimage

IMAGENET_MEAN = jnp.array([[[0.485, 0.456, 0.406]]], dtype=jnp.float32)
IMAGENET_STD = jnp.array([[[0.229, 0.224, 0.225]]], dtype=jnp.float32)


def unnormalize(x):
    return x * IMAGENET_STD + IMAGENET_MEAN


def normalize(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def random_apply(func, x, key, p):
    apply_cond = jax.random.uniform(key) < p
    return jax.lax.cond(apply_cond, func, lambda x: x, x)


def _gaussian_kernel(kernel_size, sigma, n_channels, dtype):
    x = jnp.arange(-kernel_size // 2 + 1, kernel_size // 2 + 1, dtype=dtype)
    g = jnp.exp(-(jnp.power(x, 2) / (2 * jnp.power(sigma, 2))))
    g_norm2d = jnp.power(jnp.sum(g), 2)
    g_kernel = jnp.outer(g, g) / g_norm2d
    g_kernel = jnp.expand_dims(g_kernel, axis=-1)
    return jnp.expand_dims(jnp.tile(g_kernel, (1, 1, n_channels)), axis=-1)


def random_blur(img, key, p=0.2):
    kernel = _gaussian_kernel(kernel_size=3, sigma=1.0, n_channels=3, dtype=img.dtype)

    def apply_blur(img):
        kernel_trans = jnp.transpose(kernel, (0, 1, 3, 2))
        img_b = jnp.expand_dims(img, 0)
        out = jax.lax.conv_general_dilated(
            img_b,
            kernel_trans,
            window_strides=(1, 1),
            padding="SAME",
            dimension_numbers=("NHWC", "HWIO", "NHWC"),
            feature_group_count=3,
        )
        return out[0]

    return random_apply(apply_blur, img, key, p)


def random_separable_blur(
    img, key, p=0.5, sigma_range=(0.1, 2.0), kernel_frac=0.1
):
    """DINO/BYOL separable 1D reflect-padded Gaussian blur with random sigma."""
    key_apply, key_sigma = jax.random.split(key)
    h, w, _ = img.shape
    radius = max(1, int(round(0.5 * float(kernel_frac) * int(h))))
    ksize = 2 * radius + 1

    def apply_blur(im):
        sigma = jax.random.uniform(
            key_sigma, (), minval=float(sigma_range[0]), maxval=float(sigma_range[1])
        )
        coords = jnp.arange(-radius, radius + 1, dtype=im.dtype)
        g1d = jnp.exp(-0.5 * jnp.square(coords / jnp.maximum(sigma, 1e-4)))
        g1d = g1d / jnp.sum(g1d)

        # Fused 1D separable stencil passes with reflect border padding.
        # Avoids vmap(conv_general_dilated(..., feature_group_count=C)) lowering
        # to a pathological (B * C)-group convolution across thousands of views.
        im_h = jnp.pad(im, ((radius, radius), (0, 0), (0, 0)), mode="reflect")
        out_h = sum(g1d[t] * im_h[t : t + h, :, :] for t in range(ksize))

        im_w = jnp.pad(out_h, ((0, 0), (radius, radius), (0, 0)), mode="reflect")
        out = sum(g1d[t] * im_w[:, t : t + w, :] for t in range(ksize))
        return jnp.clip(out, 0.0, 1.0)

    return random_apply(apply_blur, img, key_apply, p)


def random_solarize(image, key, p=0.2):
    return random_apply(
        lambda img: jnp.where(img >= 0.5, 1.0 - img, img), image, key, p
    )


def random_resized_crop_with_box(
    image,
    key,
    target_size,
    crop_area=(0.08, 1.0),
    crop_aspect_ratio=(0.75, 1.333333333),
    valid_hw=None,
    log_uniform_aspect=True,
    scale_u8=False,
):
    """Exact clamped RandomResizedCrop inside [0:valid_h, 0:valid_w] (0% OOB).

    Returns ``(cropped_image, realized_area_fraction, norm_box_y0x0hw)`` where
    ``norm_box_y0x0hw = (y0/vh, x0/vw, crop_h/vh, crop_w/vw)`` in ``[0, 1]^4``.
    """
    buf_h, buf_w, _ = image.shape
    if valid_hw is None:
        vh_i = jnp.asarray(buf_h, dtype=jnp.int32)
        vw_i = jnp.asarray(buf_w, dtype=jnp.int32)
    else:
        vh_i = jnp.clip(jnp.asarray(valid_hw[0], dtype=jnp.int32), 1, buf_h)
        vw_i = jnp.clip(jnp.asarray(valid_hw[1], dtype=jnp.int32), 1, buf_w)
    vh = vh_i.astype(jnp.float32)
    vw = vw_i.astype(jnp.float32)

    k_area, k_asp, k_y, k_x = jax.random.split(key, 4)
    valid_area = vh * vw
    u_area = jax.random.uniform(
        k_area, (), minval=float(crop_area[0]), maxval=float(crop_area[1])
    )
    target_area = u_area * valid_area

    if log_uniform_aspect:
        log_r = jax.random.uniform(
            k_asp,
            (),
            minval=jnp.log(float(crop_aspect_ratio[0])),
            maxval=jnp.log(float(crop_aspect_ratio[1])),
        )
        aspect = jnp.exp(log_r)
    else:
        aspect = jax.random.uniform(
            k_asp,
            (),
            minval=float(crop_aspect_ratio[0]),
            maxval=float(crop_aspect_ratio[1]),
        )

    crop_w = jnp.clip(jnp.sqrt(target_area * aspect), 1.0, vw)
    crop_h = jnp.clip(jnp.sqrt(target_area / aspect), 1.0, vh)
    realized_area = jnp.clip(
        (crop_w * crop_h) / jnp.maximum(valid_area, 1.0), 1e-4, 1.0
    )

    y0 = jax.random.uniform(k_y, (), minval=0.0, maxval=jnp.maximum(vh - crop_h, 0.0))
    x0 = jax.random.uniform(k_x, (), minval=0.0, maxval=jnp.maximum(vw - crop_w, 0.0))
    norm_box = jnp.stack(
        [
            y0 / jnp.maximum(vh, 1.0),
            x0 / jnp.maximum(vw, 1.0),
            crop_h / jnp.maximum(vh, 1.0),
            crop_w / jnp.maximum(vw, 1.0),
        ],
        axis=0,
    ).astype(jnp.float32)

    coords = (jnp.arange(int(target_size), dtype=jnp.float32) + 0.5) / float(
        target_size
    )
    y_1d = jnp.clip(y0 + coords * crop_h - 0.5, 0.0, jnp.maximum(vh - 1.0, 0.0))
    x_1d = jnp.clip(x0 + coords * crop_w - 0.5, 0.0, jnp.maximum(vw - 1.0, 0.0))

    y_lo = jnp.clip(jnp.floor(y_1d).astype(jnp.int32), 0, jnp.maximum(vh_i - 1, 0))
    y_hi = jnp.clip(y_lo + 1, 0, jnp.maximum(vh_i - 1, 0))
    wy = (y_1d - y_lo.astype(jnp.float32))[:, None, None]

    x_lo = jnp.clip(jnp.floor(x_1d).astype(jnp.int32), 0, jnp.maximum(vw_i - 1, 0))
    x_hi = jnp.clip(x_lo + 1, 0, jnp.maximum(vw_i - 1, 0))
    wx = (x_1d - x_lo.astype(jnp.float32))[None, :, None]

    c00 = image[y_lo[:, None], x_lo[None, :]].astype(jnp.float32)
    c01 = image[y_lo[:, None], x_hi[None, :]].astype(jnp.float32)
    c10 = image[y_hi[:, None], x_lo[None, :]].astype(jnp.float32)
    c11 = image[y_hi[:, None], x_hi[None, :]].astype(jnp.float32)
    top = c00 * (1.0 - wx) + c01 * wx
    bot = c10 * (1.0 - wx) + c11 * wx
    cropped = top * (1.0 - wy) + bot * wy
    if scale_u8:
        cropped = cropped * jnp.float32(1.0 / 255.0)
    return cropped, realized_area, norm_box


def random_resized_crop_with_area(
    image,
    key,
    target_size,
    crop_area=(0.08, 1.0),
    crop_aspect_ratio=(0.75, 1.333333333),
    valid_hw=None,
    log_uniform_aspect=True,
    scale_u8=False,
):
    """Exact clamped RandomResizedCrop inside [0:valid_h, 0:valid_w] (0% OOB)."""
    cropped, realized_area, _ = random_resized_crop_with_box(
        image,
        key,
        target_size,
        crop_area=crop_area,
        crop_aspect_ratio=crop_aspect_ratio,
        valid_hw=valid_hw,
        log_uniform_aspect=log_uniform_aspect,
        scale_u8=scale_u8,
    )
    return cropped, realized_area


def random_grayscale(image, key, p=0.1):
    def to_gray(img):
        gray = pix.rgb_to_grayscale(img)
        return jnp.tile(gray, (1, 1, 3))

    return random_apply(to_gray, image, key, p)


def random_affine(image, key, target_size, do_crop=False, do_affine=True, scale=(0.8, 2.0), rotation=(-18.0, 18.0), translation=(-0.25, 0.25), shearing=(0.0, 0.0), crop_area=(0.08, 1.0), crop_aspect_ratio=(0.75, 1.333)):
    height, width, channels = image.shape
    keys = jax.random.split(key, 9)

    sx, sy = 1.0, 1.0
    theta = 0.0
    tx, ty = 0.0, 0.0
    use_shear = do_affine and shearing != (0.0, 0.0)
    shx, shy = 0.0, 0.0

    if do_affine:
        # Scale
        scale_factors = jax.random.uniform(keys[0], (2,), minval=scale[0], maxval=scale[1])
        sx *= scale_factors[0]
        sy *= scale_factors[1]

        # Rotation
        theta = jax.random.uniform(keys[1], (), minval=rotation[0] * jnp.pi / 180, maxval=rotation[1] * jnp.pi / 180)

        # Translation (applied in original image space before scaling, so we multiply by width/height)
        translation_factors = jax.random.uniform(
            keys[2], (2,), minval=translation[0], maxval=translation[1]
        )
        tx += translation_factors[0] * width
        ty += translation_factors[1] * height

        if use_shear:
            shear_key = jax.random.fold_in(key, 999)
            shear_factors = jax.random.uniform(
                shear_key, (2,), minval=shearing[0], maxval=shearing[1]
            )
            shx, shy = shear_factors[0], shear_factors[1]

    if do_crop:
        target_area = jax.random.uniform(keys[5], minval=crop_area[0], maxval=crop_area[1]) * (width * height)
        aspect_ratio = jax.random.uniform(keys[6], minval=crop_aspect_ratio[0], maxval=crop_aspect_ratio[1])
        crop_w = jnp.sqrt(target_area * aspect_ratio)
        crop_h = jnp.sqrt(target_area / aspect_ratio)

        crop_sx = width / crop_w
        crop_sy = height / crop_h

        tx_max = jnp.maximum(0.5 - crop_w / (2 * width), 0.0)
        ty_max = jnp.maximum(0.5 - crop_h / (2 * height), 0.0)

        tx_crop = jax.random.uniform(keys[7], minval=-tx_max, maxval=tx_max)
        ty_crop = jax.random.uniform(keys[8], minval=-ty_max, maxval=ty_max)

        # accumulate
        sx *= crop_sx
        sy *= crop_sy
        tx += tx_crop * width
        ty += ty_crop * height

    # 1. Base Scale (Output to Input Pixel coordinates)
    scale_x_base = width / target_size
    scale_y_base = height / target_size

    # 2. Build transformation matrices
    cos_t = jnp.cos(-theta)
    sin_t = jnp.sin(-theta)

    R_inv = jnp.array([
        [cos_t, -sin_t, 0.0],
        [sin_t, cos_t, 0.0],
        [0.0, 0.0, 1.0]
    ])

    S_inv = jnp.array([
        [1.0 / sx, 0.0, 0.0],
        [0.0, 1.0 / sy, 0.0],
        [0.0, 0.0, 1.0]
    ])

    T_inv = jnp.array([
        [1.0, 0.0, -tx],
        [0.0, 1.0, -ty],
        [0.0, 0.0, 1.0]
    ])

    M_base = jnp.array([
        [scale_x_base, 0.0, 0.0],
        [0.0, scale_y_base, 0.0],
        [0.0, 0.0, 1.0]
    ])

    # Compose matrices in correct order; when shearing == (0.0, 0.0) keep
    # exact legacy matrix multiplication order bit-for-bit.
    if use_shear:
        det = 1.0 - shx * shy
        det = jnp.where(jnp.abs(det) < 1e-4, 1.0, det)
        Sh_inv = jnp.array([
            [1.0 / det, -shx / det, 0.0],
            [-shy / det, 1.0 / det, 0.0],
            [0.0, 0.0, 1.0],
        ])
        M = T_inv @ R_inv @ Sh_inv @ S_inv @ M_base
    else:
        M = T_inv @ R_inv @ S_inv @ M_base

    # Border modes: 0=reflect, 1=nearest (edge), 2=constant
    mode_idx = jax.random.randint(keys[3], (), minval=0, maxval=3)
    cvals = jax.random.uniform(keys[4], (3,), minval=0.0, maxval=1.0)

    target_shape = (target_size, target_size)
    y_out, x_out = jnp.meshgrid(
        jnp.arange(target_shape[0]), jnp.arange(target_shape[1]), indexing="ij"
    )

    # Map output center to input center using exact pixel centers
    cx_out = (target_size - 1) / 2.0
    cy_out = (target_size - 1) / 2.0

    cx_in = (width - 1) / 2.0
    cy_in = (height - 1) / 2.0

    x_c = x_out - cx_out
    y_c = y_out - cy_out

    x_in_c = M[0, 0] * x_c + M[0, 1] * y_c + M[0, 2]
    y_in_c = M[1, 0] * x_c + M[1, 1] * y_c + M[1, 2]

    x_in = x_in_c + cx_in
    y_in = y_in_c + cy_in

    def map_channel(c):
        res_reflect = jax.scipy.ndimage.map_coordinates(
            image[..., c], [y_in, x_in], order=1, mode="reflect"
        )
        res_nearest = jax.scipy.ndimage.map_coordinates(
            image[..., c], [y_in, x_in], order=1, mode="nearest"
        )

        padded_img = jnp.pad(
            image[..., c], 1, mode="constant", constant_values=cvals[c]
        )
        res_constant = jax.scipy.ndimage.map_coordinates(
            padded_img, [y_in + 1, x_in + 1], order=1, mode="nearest"
        )

        return jax.lax.switch(
            mode_idx, [lambda: res_reflect, lambda: res_nearest, lambda: res_constant]
        )

    transformed = jax.vmap(map_channel)(jnp.arange(channels))
    return jnp.transpose(transformed, (1, 2, 0))


def apply_preprocessing_with_area_and_box(
    x,
    key,
    augs,
    target_size=None,
    valid_hw=None,
    scale_u8=False,
):
    in_shape = x.shape
    orig_height = in_shape[0]
    orig_width = in_shape[1]
    channels = in_shape[-1]

    if target_size is None:
        target_size = min(orig_height, orig_width)

    # Fast, zero-OOB DINO/BYOL pipeline: clamped RandomResizedCrop FIRST on
    # [0:valid_h, 0:valid_w], then flip, probabilistic ColorJitter, Grayscale,
    # separable GaussianBlur, Solarization on the cropped target_size image.
    if (
        getattr(augs, "crop_first", False)
        and augs.crop > 0.0
        and augs.affine <= 0.0
    ):
        keys = jax.random.split(key, 12)
        x, realized_area, norm_box4 = random_resized_crop_with_box(
            x,
            keys[0],
            target_size=target_size,
            crop_area=augs.crop_area,
            crop_aspect_ratio=augs.crop_aspect_ratio,
            valid_hw=valid_hw,
            log_uniform_aspect=getattr(augs, "log_uniform_aspect", True),
            scale_u8=scale_u8,
        )
        if augs.flip > 0.0:
            do_flip = jax.random.uniform(keys[1]) < augs.flip
            x = jax.lax.cond(do_flip, pix.flip_left_right, lambda im: im, x)
            flipped = do_flip.astype(jnp.float32)
        else:
            flipped = jnp.zeros((), dtype=jnp.float32)
        crop_box = jnp.concatenate([norm_box4, flipped[None]], axis=0)

        has_cj = (
            augs.brightness != (0.0, 0.0)
            or (augs.contrast != (1.0, 1.0) and augs.contrast != (0.0, 0.0))
            or (augs.saturation != (1.0, 1.0) and augs.saturation != (0.0, 0.0))
            or augs.hue != (0.0, 0.0)
        )
        cj_prob = float(getattr(augs, "color_jitter_prob", 1.0))
        if has_cj and cj_prob > 0.0:
            def _do_cj(im):
                if augs.brightness != (0.0, 0.0):
                    im = jnp.clip(
                        pix.random_brightness(
                            key=keys[3], image=im, max_delta=augs.brightness[1]
                        ),
                        0.0,
                        1.0,
                    )
                if augs.contrast != (1.0, 1.0) and augs.contrast != (0.0, 0.0):
                    im = jnp.clip(
                        pix.random_contrast(
                            key=keys[4],
                            image=im,
                            lower=augs.contrast[0],
                            upper=augs.contrast[1],
                        ),
                        0.0,
                        1.0,
                    )
                if augs.saturation != (1.0, 1.0) and augs.saturation != (0.0, 0.0):
                    im = jnp.clip(
                        pix.random_saturation(
                            key=keys[5],
                            image=im,
                            lower=augs.saturation[0],
                            upper=augs.saturation[1],
                        ),
                        0.0,
                        1.0,
                    )
                if augs.hue != (0.0, 0.0):
                    im = jnp.clip(
                        pix.random_hue(
                            key=keys[6], image=im, max_delta=augs.hue[1]
                        ),
                        0.0,
                        1.0,
                    )
                return im

            if cj_prob < 1.0:
                x = random_apply(_do_cj, x, keys[2], p=cj_prob)
            else:
                x = _do_cj(x)

        if augs.grayscale > 0.0:
            x = random_grayscale(x, p=augs.grayscale, key=keys[7])

        blur_p = float(getattr(augs, "blur", 0.0))
        if blur_p > 0.0:
            kfrac = float(getattr(augs, "blur_kernel_frac", 0.0))
            if kfrac > 0.0:
                x = random_separable_blur(
                    x,
                    key=keys[8],
                    p=blur_p,
                    sigma_range=getattr(augs, "blur_sigma", (0.1, 2.0)),
                    kernel_frac=kfrac,
                )
            else:
                x = random_blur(x, key=keys[8], p=blur_p)

        sol_p = float(getattr(augs, "solarize", 0.0))
        if sol_p > 0.0:
            x = random_solarize(x, key=keys[9], p=sol_p)

        if getattr(augs, "rot90", 0.0) > 0.0:
            key_apply, key_k = jax.random.split(keys[10])
            k = jax.random.randint(key_k, (), minval=0, maxval=4)

            def _do_rot90(img):
                return jax.lax.switch(
                    k,
                    [
                        lambda im: im,
                        lambda im: pix.rot90(im, k=1),
                        lambda im: pix.rot90(im, k=2),
                        lambda im: pix.rot90(im, k=3),
                    ],
                    img,
                )

            x = random_apply(_do_rot90, x, key_apply, p=augs.rot90)

        return x, realized_area, crop_box

    x = x.astype(jnp.float32)
    if scale_u8:
        x = x * jnp.float32(1.0 / 255.0)
    keys = jax.random.split(key, 20)
    idx = 0

    if augs.grayscale > 0.0:
        x = random_grayscale(x, p=augs.grayscale, key=keys[idx])
        idx += 1

    if augs.brightness != (0.0, 0.0):
        x = jnp.clip(
            pix.random_brightness(key=keys[idx], image=x, max_delta=augs.brightness[1]),
            min=0.0,
            max=1.0,
        )
        idx += 1
    if augs.contrast != (1.0, 1.0) and augs.contrast != (0.0, 0.0):
        x = jnp.clip(
            pix.random_contrast(key=keys[idx], image=x, lower=augs.contrast[0], upper=augs.contrast[1]),
            min=0.0,
            max=1.0,
        )
        idx += 1
    if augs.saturation != (1.0, 1.0) and augs.saturation != (0.0, 0.0):
        x = jnp.clip(
            pix.random_saturation(key=keys[idx], image=x, lower=augs.saturation[0], upper=augs.saturation[1]),
            min=0.0,
            max=1.0,
        )
        idx += 1
    if augs.hue != (0.0, 0.0):
        x = jnp.clip(
            pix.random_hue(key=keys[idx], image=x, max_delta=augs.hue[1]), min=0.0, max=1.0
        )
        idx += 1

    if augs.flip > 0.0:
        do_flip = jax.random.uniform(keys[idx]) < augs.flip
        x = jax.lax.cond(do_flip, pix.flip_left_right, lambda im: im, x)
        flipped = do_flip.astype(jnp.float32)
        idx += 1
    else:
        flipped = jnp.zeros((), dtype=jnp.float32)

    realized_area = jnp.ones((), dtype=jnp.float32)
    norm_box4 = jnp.array([0.0, 0.0, 1.0, 1.0], dtype=jnp.float32)
    if augs.affine > 0.0 or augs.crop > 0.0:
        if augs.crop > 0.0 and augs.affine <= 0.0:
            k_probe = jax.random.split(keys[idx], 9)
            u_a = jax.random.uniform(
                k_probe[5], minval=augs.crop_area[0], maxval=augs.crop_area[1]
            )
            realized_area = jnp.clip(u_a, 1e-4, 1.0)
            asp = jax.random.uniform(
                k_probe[6],
                minval=augs.crop_aspect_ratio[0],
                maxval=augs.crop_aspect_ratio[1],
            )
            cw = jnp.sqrt(u_a * float(orig_width * orig_height) * asp)
            ch = jnp.sqrt(u_a * float(orig_width * orig_height) / asp)
            tx_m = jnp.maximum(0.5 - cw / (2.0 * float(orig_width)), 0.0)
            ty_m = jnp.maximum(0.5 - ch / (2.0 * float(orig_height)), 0.0)
            tx_c = jax.random.uniform(k_probe[7], minval=-tx_m, maxval=tx_m)
            ty_c = jax.random.uniform(k_probe[8], minval=-ty_m, maxval=ty_m)
            nh = jnp.clip(ch / float(orig_height), 1e-4, 1.0)
            nw = jnp.clip(cw / float(orig_width), 1e-4, 1.0)
            ny0 = jnp.clip(0.5 + ty_c - 0.5 * nh, 0.0, 1.0 - nh)
            nx0 = jnp.clip(0.5 + tx_c - 0.5 * nw, 0.0, 1.0 - nw)
            nx0_src = jnp.where(flipped > 0.5, 1.0 - nx0 - nw, nx0)
            norm_box4 = jnp.stack([ny0, nx0_src, nh, nw], axis=0).astype(jnp.float32)
        x = random_affine(
            x,
            target_size=target_size,
            key=keys[idx],
            do_crop=augs.crop > 0.0,
            do_affine=augs.affine > 0.0,
            scale=augs.scale,
            rotation=augs.rotation,
            translation=augs.translation,
            shearing=getattr(augs, "shearing", (0.0, 0.0)),
            crop_area=augs.crop_area,
            crop_aspect_ratio=augs.crop_aspect_ratio,
        )
        idx += 1
    else:
        # Basic resize to target_size if affine is not used
        y_out, x_out = jnp.meshgrid(
            jnp.arange(target_size), jnp.arange(target_size), indexing="ij"
        )
        scale_y = orig_height / target_size
        scale_x = orig_width / target_size
        y_in = y_out * scale_y
        x_in = x_out * scale_x

        def map_channel_resize(c):
            return jax.scipy.ndimage.map_coordinates(
                x[..., c], [y_in, x_in], order=1, mode="reflect"
            )

        x = jax.vmap(map_channel_resize)(jnp.arange(channels))
        x = jnp.transpose(x, (1, 2, 0))

    if getattr(augs, "blur", 0.0) > 0.0:
        kfrac = float(getattr(augs, "blur_kernel_frac", 0.0))
        if kfrac > 0.0:
            x = random_separable_blur(
                x,
                key=keys[idx],
                p=augs.blur,
                sigma_range=getattr(augs, "blur_sigma", (0.1, 2.0)),
                kernel_frac=kfrac,
            )
        else:
            x = random_blur(x, key=keys[idx], p=augs.blur)
        idx += 1

    if getattr(augs, "solarize", 0.0) > 0.0:
        x = random_solarize(x, key=keys[idx], p=augs.solarize)
        idx += 1

    if getattr(augs, "rot90", 0.0) > 0.0:
        key_apply, key_k = jax.random.split(keys[idx])
        k = jax.random.randint(key_k, (), minval=0, maxval=4)

        def _do_rot90(img):
            return jax.lax.switch(
                k,
                [
                    lambda im: im,
                    lambda im: pix.rot90(im, k=1),
                    lambda im: pix.rot90(im, k=2),
                    lambda im: pix.rot90(im, k=3),
                ],
                img,
            )

        x = random_apply(_do_rot90, x, key_apply, p=augs.rot90)
        idx += 1

    crop_box = jnp.concatenate([norm_box4, flipped[None]], axis=0)
    return x, realized_area, crop_box


def apply_preprocessing_with_area(
    x,
    key,
    augs,
    target_size=None,
    valid_hw=None,
    scale_u8=False,
):
    out, area, _ = apply_preprocessing_with_area_and_box(
        x,
        key,
        augs,
        target_size=target_size,
        valid_hw=valid_hw,
        scale_u8=scale_u8,
    )
    return out, area


def apply_preprocessing(
    x,
    key,
    augs,
    target_size=None,
    valid_hw=None,
):
    out, _ = apply_preprocessing_with_area(
        x, key, augs, target_size=target_size, valid_hw=valid_hw
    )
    return out


def _pad_batch_axis(arr, pad_b: int):
    if pad_b <= 0 or arr is None:
        return arr
    tail = jnp.broadcast_to(arr[-1:], (pad_b, *arr.shape[1:]))
    return jnp.concatenate([arr, tail], axis=0)


@partial(
    jax.jit,
    static_argnames=[
        "augs",
        "image_variants",
        "img_size",
        "aug_chunk_size",
        "out_dtype",
        "return_crop_areas",
        "return_crop_boxes",
    ],
)
def batched_augment(
    images,
    key,
    augs,
    image_variants,
    img_size,
    aug_chunk_size=0,
    out_dtype=None,
    valid_hw=None,
    return_crop_areas=False,
    return_crop_boxes=False,
):
    batch_size = images.shape[0]
    keys = jax.random.split(key, batch_size * image_variants).reshape(
        (batch_size, image_variants, *key.shape)
    )
    use_u8_crop_first = bool(
        jnp.issubdtype(images.dtype, jnp.uint8)
        and getattr(augs, "crop_first", False)
        and augs.crop > 0.0
        and augs.affine <= 0.0
    )

    def augment_variants(img, variant_keys, vhw):
        return jax.vmap(
            lambda k: apply_preprocessing_with_area_and_box(
                img,
                k,
                augs,
                img_size,
                valid_hw=vhw,
                scale_u8=use_u8_crop_first,
            )
        )(variant_keys)

    def _finish(x):
        if out_dtype is not None:
            return normalize(x).astype(out_dtype)
        return x

    def _pack(im, ar, bx):
        if return_crop_areas and return_crop_boxes:
            return im, ar, bx
        if return_crop_areas:
            return im, ar
        if return_crop_boxes:
            return im, bx
        return im

    if aug_chunk_size and aug_chunk_size < batch_size:
        n_chunks = (batch_size + aug_chunk_size - 1) // aug_chunk_size
        pad_b = n_chunks * aug_chunk_size - batch_size
        img_pad = _pad_batch_axis(images, pad_b)
        key_pad = _pad_batch_axis(keys, pad_b)
        vhw_pad = _pad_batch_axis(valid_hw, pad_b)
        img_chunks = img_pad.reshape(n_chunks, aug_chunk_size, *images.shape[1:])
        key_chunks = key_pad.reshape(
            n_chunks, aug_chunk_size, image_variants, *key.shape
        )
        vhw_chunks = (
            vhw_pad.reshape(n_chunks, aug_chunk_size, 2)
            if vhw_pad is not None
            else None
        )

        def _body(_, xs):
            img_c, key_c, vhw_c = xs
            if not use_u8_crop_first:
                img_c = img_c.astype(jnp.float32) / 255.0
            imgs_out, areas_out, boxes_out = jax.vmap(augment_variants)(
                img_c, key_c, vhw_c
            )
            return None, (_finish(imgs_out), areas_out, boxes_out)

        _, (chunked, chunked_areas, chunked_boxes) = jax.lax.scan(
            _body, None, (img_chunks, key_chunks, vhw_chunks)
        )
        total_b = n_chunks * aug_chunk_size
        out_imgs = chunked.reshape(
            total_b, image_variants, img_size, img_size, images.shape[-1]
        )[:batch_size]
        out_areas = chunked_areas.reshape(total_b, image_variants)[:batch_size]
        out_boxes = chunked_boxes.reshape(total_b, image_variants, 5)[:batch_size]
        return _pack(out_imgs, out_areas, out_boxes)

    if not use_u8_crop_first:
        images = images.astype(jnp.float32) / 255.0
    augmented_images, areas, boxes = jax.vmap(augment_variants)(
        images, keys, valid_hw
    )
    out_imgs = _finish(augmented_images)
    return _pack(out_imgs, areas, boxes)


@partial(
    jax.jit,
    static_argnames=[
        "augs",
        "n_global",
        "n_local",
        "img_size",
        "local_size",
        "aug_chunk_size",
        "out_dtype",
        "return_crop_areas",
        "return_crop_boxes",
    ],
)
def batched_augment_multicrop(
    images,
    key,
    augs,
    n_global,
    n_local,
    img_size,
    local_size,
    aug_chunk_size=0,
    out_dtype=None,
    valid_hw=None,
    return_crop_areas=False,
    return_crop_boxes=False,
):
    """DINO-style multi-crop: n_global large-area crops at img_size +
    n_local small-area crops at local_size, all from the same base image.

    Per-group crop-area ranges come from augs.global_crop_area /
    augs.local_crop_area (enforcing crop > 0 and affine == 0 so multi-crop
    always executes true scale-partitioned RandomResizedCrop). Supports
    asymmetric global blur/solarize schedules via global_blur_probs /
    global_solarize_probs (split evenly across the first half and second half
    of global crops) and optional per-image valid_hw bounds.
    """
    batch_size = images.shape[0]
    n_views = n_global + n_local
    keys = jax.random.split(key, batch_size * n_views).reshape(
        (batch_size, n_views, *key.shape)
    )
    eff_crop = 1.0 if augs.crop <= 0.0 else augs.crop
    augs_global_base = augs.replace(
        crop_area=augs.global_crop_area, crop=eff_crop, affine=0.0
    )
    augs_local = augs.replace(
        crop_area=augs.local_crop_area, crop=eff_crop, affine=0.0
    )
    g_blur = getattr(augs, "global_blur_probs", (-1.0, -1.0))
    g_sol = getattr(augs, "global_solarize_probs", (0.0, 0.0))
    use_asym_global = float(g_blur[0]) >= 0.0
    if use_asym_global:
        augs_g0 = augs_global_base.replace(
            blur=float(g_blur[0]), solarize=float(g_sol[0])
        )
        augs_g1 = augs_global_base.replace(
            blur=float(g_blur[1]), solarize=float(g_sol[1])
        )
    else:
        augs_g0 = augs_global_base
        augs_g1 = augs_global_base

    use_u8_crop_first = bool(
        jnp.issubdtype(images.dtype, jnp.uint8)
        and getattr(augs, "crop_first", False)
    )

    def augment_variants(img, variant_keys, vhw):
        if use_asym_global and n_global >= 2:
            n_g0 = n_global // 2
            if n_g0 == 1:
                g0_single, a0_single, b0_single = apply_preprocessing_with_area_and_box(
                    img,
                    variant_keys[0],
                    augs_g0,
                    img_size,
                    valid_hw=vhw,
                    scale_u8=use_u8_crop_first,
                )
                g0_part = g0_single[None, ...]
                a0_part = a0_single[None]
                b0_part = b0_single[None, :]
            else:
                g0_part, a0_part, b0_part = jax.vmap(
                    lambda k: apply_preprocessing_with_area_and_box(
                        img,
                        k,
                        augs_g0,
                        img_size,
                        valid_hw=vhw,
                        scale_u8=use_u8_crop_first,
                    )
                )(variant_keys[:n_g0])
            g1_part, a1_part, b1_part = jax.vmap(
                lambda k: apply_preprocessing_with_area_and_box(
                    img,
                    k,
                    augs_g1,
                    img_size,
                    valid_hw=vhw,
                    scale_u8=use_u8_crop_first,
                )
            )(variant_keys[n_g0:n_global])
            globals_ = jnp.concatenate([g0_part, g1_part], axis=0)
            areas_g = jnp.concatenate([a0_part, a1_part], axis=0)
            boxes_g = jnp.concatenate([b0_part, b1_part], axis=0)
        else:
            globals_, areas_g, boxes_g = jax.vmap(
                lambda k: apply_preprocessing_with_area_and_box(
                    img,
                    k,
                    augs_g0,
                    img_size,
                    valid_hw=vhw,
                    scale_u8=use_u8_crop_first,
                )
            )(variant_keys[:n_global])
        locals_, areas_l, boxes_l = jax.vmap(
            lambda k: apply_preprocessing_with_area_and_box(
                img,
                k,
                augs_local,
                local_size,
                valid_hw=vhw,
                scale_u8=use_u8_crop_first,
            )
        )(variant_keys[n_global:])
        areas_all = jnp.concatenate([areas_g, areas_l], axis=0)
        boxes_all = jnp.concatenate([boxes_g, boxes_l], axis=0)
        return globals_, locals_, areas_all, boxes_all

    def _finish(x):
        if out_dtype is not None:
            return normalize(x).astype(out_dtype)
        return x

    def _pack(pair, ar, bx):
        if return_crop_areas and return_crop_boxes:
            return pair, ar, bx
        if return_crop_areas:
            return pair, ar
        if return_crop_boxes:
            return pair, bx
        return pair

    if aug_chunk_size and aug_chunk_size < batch_size:
        n_chunks = (batch_size + aug_chunk_size - 1) // aug_chunk_size
        pad_b = n_chunks * aug_chunk_size - batch_size
        img_pad = _pad_batch_axis(images, pad_b)
        key_pad = _pad_batch_axis(keys, pad_b)
        vhw_pad = _pad_batch_axis(valid_hw, pad_b)
        img_chunks = img_pad.reshape(n_chunks, aug_chunk_size, *images.shape[1:])
        key_chunks = key_pad.reshape(
            n_chunks, aug_chunk_size, n_views, *key.shape
        )
        vhw_chunks = (
            vhw_pad.reshape(n_chunks, aug_chunk_size, 2)
            if vhw_pad is not None
            else None
        )

        def _body(_, xs):
            img_c, key_c, vhw_c = xs
            if not use_u8_crop_first:
                img_c = img_c.astype(jnp.float32) / 255.0
            g, loc, ar, bx = jax.vmap(augment_variants)(img_c, key_c, vhw_c)
            return None, (_finish(g), _finish(loc), ar, bx)

        _, (chunked_g, chunked_l, chunked_a, chunked_bx) = jax.lax.scan(
            _body, None, (img_chunks, key_chunks, vhw_chunks)
        )
        c = images.shape[-1]
        total_b = n_chunks * aug_chunk_size
        out_pair = (
            chunked_g.reshape(total_b, n_global, img_size, img_size, c)[:batch_size],
            chunked_l.reshape(total_b, n_local, local_size, local_size, c)[
                :batch_size
            ],
        )
        out_areas = chunked_a.reshape(total_b, n_views)[:batch_size]
        out_boxes = chunked_bx.reshape(total_b, n_views, 5)[:batch_size]
        return _pack(out_pair, out_areas, out_boxes)

    if not use_u8_crop_first:
        images = images.astype(jnp.float32) / 255.0
    globals_, locals_, areas_, boxes_ = jax.vmap(augment_variants)(
        images, keys, valid_hw
    )
    out_pair = (_finish(globals_), _finish(locals_))
    return _pack(out_pair, areas_, boxes_)
