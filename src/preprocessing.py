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
    }


def adaptive_color_and_exposure_norm(
    img_rgb: np.ndarray, fstats: dict | None = None
) -> np.ndarray:
    """Neutralize severe RGB color casts (Shades-of-Gray p=6) and lift dark/low-contrast scenes."""
    if fstats is None:
        fstats = compute_image_forensics(img_rgb)
    out = img_rgb.astype(np.float32)

    cc = fstats["color_cast"]
    if cc > 18.0:
        alpha = float(np.clip((cc - 18.0) / 30.0, 0.0, 0.88))
        p = 6.0
        norm_c = np.power(np.mean(np.power(np.clip(out, 1.0, 255.0), p), axis=(0, 1)), 1.0 / p)
        gray_ref = float(np.mean(norm_c))
        gains = np.clip(gray_ref / (norm_c + 1e-4), 0.55, 1.85)
        wb = np.clip(out * gains[None, None, :], 0, 255)
        out = (1.0 - alpha) * out + alpha * wb

    if fstats["brightness"] < 82.0 or fstats["contrast"] < 34.0:
        u8 = np.clip(out, 0, 255).astype(np.uint8)
        lab = cv2.cvtColor(u8, cv2.COLOR_RGB2LAB)
        clip = 2.5 if fstats["brightness"] < 65.0 else 1.8
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(8, 8))
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        enh = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB).astype(np.float32)
        out = 0.65 * enh + 0.35 * out

    return np.clip(out, 0, 255).astype(np.uint8)


def restore_single_image(
    img_rgb: np.ndarray, fstats: dict | None = None, max_proc: int = 1280
) -> np.ndarray:
    """Non-generative adaptive restoration: color WB + conditional NLM denoising / unsharp deblur."""
    h, w = img_rgb.shape[:2]
    if fstats is None:
        fstats = compute_image_forensics(img_rgb)

    work = adaptive_color_and_exposure_norm(img_rgb, fstats)
    needs_denoise = fstats["noise_sigma"] > 12.0
    needs_deblur = (not needs_denoise) and (fstats["lap_var"] < 42.0)
    if not needs_denoise and not needs_deblur:
        return work

    resized = False
    if max(h, w) > max_proc:
        s = max_proc / float(max(h, w))
        work = cv2.resize(
            work,
            (max(32, int(round(w * s))), max(32, int(round(h * s)))),
            interpolation=cv2.INTER_AREA,
        )
        resized = True

    if needs_denoise:
        h_str = float(np.clip(fstats["noise_sigma"] * 0.45, 6, 18))
        work = cv2.fastNlMeansDenoisingColored(work, None, h_str, h_str, 7, 21)
    elif needs_deblur:
        blur = cv2.GaussianBlur(work, (0, 0), 2.0)
        work = cv2.addWeighted(work, 1.5, blur, -0.5, 0)

    if resized:
        work = cv2.resize(work, (w, h), interpolation=cv2.INTER_CUBIC)
    return work


def detect_is_2x2_mosaic(img_rgb: np.ndarray, fstats: dict | None = None) -> bool:
    """High-precision detector for 2x2 stitched multi-scene mosaics."""
    if fstats is None:
        fstats = compute_image_forensics(img_rgb)
    if fstats["mosaic_score"] >= 2.65:
        return True
    if fstats["is_square"] == 1 and fstats["mosaic_score"] >= 1.95:
        return True
    return False
