"""Weighted Mask Consensus (WMC) & Strict Non-Overlapping Panoptic Assembly."""

from __future__ import annotations

import cv2
import numpy as np
from .metrics import encode_rle


def cluster_and_fuse_things(
    all_candidates: list[dict],
    h: int,
    w: int,
    n_views: float,
    iou_thr: float = 0.48,
    mask_bin_thr: float = 0.48,
    class_score_thrs: dict[int, float] | None = None,
    min_areas: dict[int, int] | None = None,
) -> list[dict]:
    """
    Weighted Mask Consensus (WMC) for instance-level ensembling across models, folds, and TTA views.

    Clusters overlapping same-class masks by IoU, deduplicates per source, fuses confidence-weighted
    pixel masks inside tight bounding boxes, and outputs calibrated consensus scores.
    """
    if class_score_thrs is None:
        class_score_thrs = {2: 0.32, 3: 0.30, 4: 0.30}
    if min_areas is None:
        min_areas = {2: 20, 3: 24, 4: 12}

    by_c: dict[int, list[dict]] = {2: [], 3: [], 4: []}
    for cand in all_candidates:
        cid = int(cand["category_id"])
        if cid in by_c:
            by_c[cid].append(cand)

    fused_out = []
    for cid, cands in by_c.items():
        if not cands:
            continue
        cands.sort(key=lambda x: x["score"] * x.get("weight", 1.0), reverse=True)
        boxes, areas = [], []
        for c in cands:
            ys, xs = np.nonzero(c["mask"])
            if len(ys) == 0:
                boxes.append((0, 0, 0, 0))
                areas.append(0)
            else:
                boxes.append((int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1))
                areas.append(len(ys))

        clusters = []
        for idx, c in enumerate(cands):
            if areas[idx] == 0:
                continue
            y1, x1, y2, x2 = boxes[idx]
            m = c["mask"]
            best_ci = -1
            best_iou = iou_thr
            for ci, cl in enumerate(clusters):
                cy1, cx1, cy2, cx2 = cl["box"]
                if y2 <= cy1 or cy2 <= y1 or x2 <= cx1 or cx2 <= x1:
                    continue
                iy1, ix1 = max(y1, cy1), max(x1, cx1)
                iy2, ix2 = min(y2, cy2), min(x2, cx2)
                inter = int((m[iy1:iy2, ix1:ix2] & cl["rep_mask"][iy1:iy2, ix1:ix2]).sum())
                if inter == 0:
                    continue
                iou = inter / float(areas[idx] + cl["rep_area"] - inter)
                if iou > best_iou:
                    best_iou = iou
                    best_ci = ci
            if best_ci >= 0:
                clusters[best_ci]["members"].append(idx)
            else:
                clusters.append(
                    {"box": boxes[idx], "rep_mask": m, "rep_area": areas[idx], "members": [idx]}
                )

        s_thr = class_score_thrs.get(cid, 0.30)
        m_area = min_areas.get(cid, 16)
        for cl in clusters:
            by_src = {}
            for mi in cl["members"]:
                src = cands[mi].get("source", f"s{mi}")
                sc_w = cands[mi]["score"] * cands[mi].get("weight", 1.0)
                if src not in by_src or sc_w > by_src[src][0]:
                    by_src[src] = (sc_w, mi)
            sel = [v[1] for v in by_src.values()]

            ys1 = min(boxes[i][0] for i in sel)
            xs1 = min(boxes[i][1] for i in sel)
            ys2 = max(boxes[i][2] for i in sel)
            xs2 = max(boxes[i][3] for i in sel)
            acc = np.zeros((ys2 - ys1, xs2 - xs1), dtype=np.float32)
            w_sum = 0.0
            for i in sel:
                w_i = float(cands[i]["score"]) * float(cands[i].get("weight", 1.0))
                acc += w_i * cands[i]["mask"][ys1:ys2, xs1:xs2].astype(np.float32)
                w_sum += w_i

            consensus_score = w_sum / max(1e-6, float(n_views))
            if consensus_score < s_thr:
                continue
            sub_bin = (acc / max(1e-6, w_sum)) >= mask_bin_thr
            if int(sub_bin.sum()) < m_area:
                continue
            full_m = np.zeros((h, w), dtype=np.uint8)
            full_m[ys1:ys2, xs1:xs2] = sub_bin.astype(np.uint8)
            fused_out.append({"category_id": cid, "score": float(consensus_score), "mask": full_m})
    return fused_out


def assemble_panoptic_segments(
    stuff_prob: np.ndarray,
    things: list[dict],
    stuff_thr: float = 0.48,
    min_retention: float = 0.38,
    min_areas: dict[int, int] | None = None,
) -> list[dict]:
    """Assemble strict non-overlapping panoptic segments (Things by confidence, Stuff fills rest)."""
    if min_areas is None:
        min_areas = {1: 64, 2: 20, 3: 24, 4: 12}
    h, w = stuff_prob.shape
    occupied = np.zeros((h, w), dtype=bool)
    segs = []
    for t in sorted(things, key=lambda x: x["score"], reverse=True):
        m = t["mask"] > 0
        orig_a = int(m.sum())
        if orig_a == 0:
            continue
        clean = m & (~occupied)
        new_a = int(clean.sum())
        cid = int(t["category_id"])
        if new_a >= min_areas.get(cid, 16) and (new_a / max(1, orig_a)) >= min_retention:
            occupied |= clean
            segs.append(
                {"category_id": cid, "score": float(t["score"]), "mask": clean.astype(np.uint8)}
            )
    stuff_m = (stuff_prob >= stuff_thr) & (~occupied)
    if int(stuff_m.sum()) >= min_areas.get(1, 64):
        segs.insert(0, {"category_id": 1, "score": 1.0, "mask": stuff_m.astype(np.uint8)})
    return segs


def enforce_non_overlap_and_encode(segments: list[dict], h: int, w: int) -> list[dict]:
    """Guarantee exact (h, w), zero overlaps, single merged Stuff mask, and valid COCO RLE."""
    occupied = np.zeros((h, w), dtype=bool)
    stuff_union = np.zeros((h, w), dtype=bool)
    thing_segs = []

    sorted_segs = sorted(segments, key=lambda s: float(s.get("score", 1.0)), reverse=True)
    for s in sorted_segs:
        cid = int(s["category_id"])
        m = s["mask"]
        if m.shape != (h, w):
            m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        mb = m > 0
        if cid == 1:
            stuff_union |= mb
        else:
            orig_area = int(mb.sum())
            if orig_area == 0:
                continue
            clean = mb & (~occupied)
            new_area = int(clean.sum())
            min_ret = float(s.get("min_retention", 0.35))
            min_area = int(s.get("min_area", 16))
            if new_area >= min_area and (new_area / max(1, orig_area)) >= min_ret:
                occupied |= clean
                thing_segs.append((cid, clean))

    final_json = []
    stuff_clean = stuff_union & (~occupied)
    if int(stuff_clean.sum()) >= 64:
        final_json.append(
            {
                "category_id": 1,
                "segmentation": {"size": [int(h), int(w)], "counts": encode_rle(stuff_clean)},
            }
        )
    for cid, mask_b in thing_segs:
        final_json.append(
            {
                "category_id": int(cid),
                "segmentation": {"size": [int(h), int(w)], "counts": encode_rle(mask_b)},
            }
        )
    return final_json
