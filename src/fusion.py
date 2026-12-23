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
