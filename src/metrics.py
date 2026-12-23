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
        cid = int(s["category_id"])
        sz = s["segmentation"]["size"]
        mask = decode_rle(s["segmentation"]["counts"], sz)
        if mask.any():
            out.append({"category_id": cid, "mask": mask, "size": sz})
    return out


def compute_pq(
    gt_by_image: dict[str, list[dict]],
    pred_by_image: dict[str, list[dict]],
    eval_scale_max_side: int = 0,
) -> dict:
    """
    Compute exact dataset-accumulated Panoptic Quality (PQ = SQ * RQ) across classes.

    Matches non-overlapping predicted and ground-truth segments of identical class
    when IoU > 0.5 using O(H*W) instance-ID map intersections.
    """
    tp: dict[int, int] = {}
    fp: dict[int, int] = {}
    fn: dict[int, int] = {}
    iou_sum: dict[int, float] = {}
    all_classes: set[int] = set()

    img_ids = sorted(set(gt_by_image.keys()) | set(pred_by_image.keys()))
    for img_id in img_ids:
        gts = gt_by_image.get(img_id, [])
        preds = pred_by_image.get(img_id, [])
        if not gts and not preds:
            continue

        ref_mask = gts[0]["mask"] if gts else preds[0]["mask"]
        h, w = ref_mask.shape
        scale_h, scale_w = h, w
        if eval_scale_max_side > 0 and max(h, w) > eval_scale_max_side:
            s = eval_scale_max_side / float(max(h, w))
            scale_h, scale_w = max(1, int(round(h * s))), max(1, int(round(w * s)))

        gt_by_c: dict[int, list[np.ndarray]] = {}
        for g in gts:
            c = int(g["category_id"])
            all_classes.add(c)
            m = g["mask"]
            if (m.shape[0], m.shape[1]) != (scale_h, scale_w):
                m = cv2.resize(m, (scale_w, scale_h), interpolation=cv2.INTER_NEAREST)
            gt_by_c.setdefault(c, []).append(m)

        pr_by_c: dict[int, list[np.ndarray]] = {}
        for p in preds:
            c = int(p["category_id"])
            all_classes.add(c)
            m = p["mask"]
            if (m.shape[0], m.shape[1]) != (scale_h, scale_w):
                m = cv2.resize(m, (scale_w, scale_h), interpolation=cv2.INTER_NEAREST)
            if m.any():
                pr_by_c.setdefault(c, []).append(m)

        for c in set(gt_by_c.keys()) | set(pr_by_c.keys()):
            g_list = gt_by_c.get(c, [])
            p_list = pr_by_c.get(c, [])
            tp.setdefault(c, 0)
            fp.setdefault(c, 0)
            fn.setdefault(c, 0)
            iou_sum.setdefault(c, 0.0)
            if not g_list:
                fp[c] += len(p_list)
                continue
            if not p_list:
                fn[c] += len(g_list)
                continue

            g_map = np.zeros((scale_h, scale_w), dtype=np.int32)
            g_areas = np.zeros(len(g_list) + 1, dtype=np.int64)
            for idx, gm in enumerate(g_list, start=1):
                b = gm > 0
                g_map[b] = idx
                g_areas[idx] = int(b.sum())

            p_map = np.zeros((scale_h, scale_w), dtype=np.int32)
            p_areas = np.zeros(len(p_list) + 1, dtype=np.int64)
            for idx, pm in enumerate(p_list, start=1):
                b = pm > 0
                p_map[b] = idx
                p_areas[idx] = int(b.sum())

            both = (g_map > 0) & (p_map > 0)
            matched_g: set[int] = set()
            matched_p: set[int] = set()
            if both.any():
                stride = len(p_list) + 1
                pair_codes = (
                    g_map[both].astype(np.int64) * stride + p_map[both].astype(np.int64)
                )
                uniq, counts = np.unique(pair_codes, return_counts=True)
                for code, inter in zip(uniq[np.argsort(-counts)], counts[np.argsort(-counts)]):
                    gi = int(code // stride)
                    pi = int(code % stride)
                    if gi in matched_g or pi in matched_p:
                        continue
                    union = g_areas[gi] + p_areas[pi] - int(inter)
                    if union > 0:
                        iou = float(inter) / float(union)
                        if iou > 0.5:
                            matched_g.add(gi)
                            matched_p.add(pi)
                            tp[c] += 1
                            iou_sum[c] += iou

            fn[c] += len(g_list) - len(matched_g)
            fp[c] += len(p_list) - len(matched_p)

    if not all_classes:
        return {"PQ": 1.0, "SQ": 1.0, "RQ": 1.0, "per_class": {}}

    per_class = {}
    pqs, sqs, rqs = [], [], []
    for c in sorted(all_classes):
        t, f_p, f_n, i_s = tp[c], fp[c], fn[c], iou_sum[c]
        denom = t + 0.5 * f_p + 0.5 * f_n
        sq = (i_s / t) if t > 0 else 0.0
        rq = (t / denom) if denom > 0 else 0.0
        pq = (i_s / denom) if denom > 0 else 0.0
        per_class[int(c)] = {
            "PQ": round(pq, 5),
            "SQ": round(sq, 5),
            "RQ": round(rq, 5),
            "TP": int(t),
            "FP": int(f_p),
            "FN": int(f_n),
        }
        pqs.append(pq)
        sqs.append(sq)
        rqs.append(rq)

    return {
        "PQ": float(np.mean(pqs)),
        "SQ": float(np.mean(sqs)),
        "RQ": float(np.mean(rqs)),
        "per_class": per_class,
    }
