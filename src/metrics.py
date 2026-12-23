"""Vectorized Uncompressed COCO RLE & Dataset-Accumulated Panoptic Quality (PQ)."""

from __future__ import annotations

import json
import cv2
import numpy as np


def encode_rle(mask: np.ndarray) -> list[int]:
    """Vectorized column-major uncompressed COCO RLE encoder (starts with background run)."""
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    n = pixels.size
    if n == 0:
        return [0]
    changes = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    starts = np.empty(changes.size + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = changes
    ends = np.empty(changes.size + 1, dtype=np.int64)
    ends[:-1] = changes
    ends[-1] = n
    runs = (ends - starts).tolist()
    if pixels[0] == 1:
        runs = [0] + runs
    return runs


def decode_rle(counts: list[int], size: list[int] | tuple[int, int]) -> np.ndarray:
    """Decode column-major uncompressed COCO RLE into a uint8 (H, W) binary mask."""
    h, w = int(size[0]), int(size[1])
    arr = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for c in counts:
        c = int(c)
        if val == 1 and c > 0:
            arr[pos : pos + c] = 1
        pos += c
        val ^= 1
    return arr.reshape((w, h)).T


def parse_annotation_segments(seg_json_str: str) -> list[dict]:
    """Parse JSON segments string into a list of {'category_id', 'mask', 'size'} dicts."""
    if not isinstance(seg_json_str, str) or seg_json_str.strip() in ("", "[]"):
        return []
    raw = json.loads(seg_json_str)
    out = []
    for s in raw:
