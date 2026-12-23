"""Forensic Image Diagnostics, Non-Generative Restoration & 2x2 Mosaic Detection."""

from __future__ import annotations

import math
import cv2
import numpy as np


def compute_image_forensics(img_rgb: np.ndarray) -> dict:
    """Measure noise sigma, RGB color cast, exposure, blur, and 2x2 mosaic seam ratio."""
    h, w = img_rgb.shape[:2]
    if max(h, w) > 768:
        s = 768.0 / max(h, w)
        small = cv2.resize(
            img_rgb, (max(32, int(w * s)), max(32, int(h * s))), interpolation=cv2.INTER_AREA
        )
    else:
        small = img_rgb
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32)

    # 1. Noise sigma via Immerkaer 3x3 Laplacian MAD estimator
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    resp = cv2.filter2D(gray, -1, kernel)
    noise_sigma = float(np.median(np.abs(resp)) * math.sqrt(math.pi / 2.0) / 6.0)

    # 2. Color cast & luminance statistics
    means = small.reshape(-1, 3).mean(axis=0)
    color_cast = float(means.max() - means.min())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    # 3. Blur proxy via smoothed Laplacian variance
    lap_var = float(cv2.Laplacian(cv2.GaussianBlur(gray, (3, 3), 0.8), cv2.CV_32F).var())

    # 4. 2x2 Mosaic central cross-seam discontinuity ratio
    sh, sw = small.shape[:2]
    mh, mw = sh // 2, sw // 2
    img_f = small.astype(np.float32)
    row_diffs = np.mean(np.abs(img_f[1:, :, :] - img_f[:-1, :, :]), axis=(1, 2))
    col_diffs = np.mean(np.abs(img_f[:, 1:, :] - img_f[:, :-1, :]), axis=(0, 2))
    h_seam = float(row_diffs[max(0, mh - 2) : min(len(row_diffs), mh + 2)].max())
    v_seam = float(col_diffs[max(0, mw - 2) : min(len(col_diffs), mw + 2)].max())
    h_bg = float(np.median(row_diffs[max(0, mh - 40) : min(len(row_diffs), mh + 40)])) + 1e-4
    v_bg = float(np.median(col_diffs[max(0, mw - 40) : min(len(col_diffs), mw + 40)])) + 1e-4
    h_ratio = h_seam / h_bg
    v_ratio = v_seam / v_bg

    return {
        "orig_h": int(h),
        "orig_w": int(w),
        "is_square": int(abs(h - w) <= 2),
        "noise_sigma": round(noise_sigma, 3),
        "color_cast": round(color_cast, 3),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "lap_var": round(lap_var, 2),
        "h_seam_ratio": round(h_ratio, 3),
        "v_seam_ratio": round(v_ratio, 3),
        "mosaic_score": round(float(min(h_ratio, v_ratio)), 3),
