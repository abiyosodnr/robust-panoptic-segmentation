# Technical Methodology & Engineering Notes

## 1. Forensic Data Analysis & Integrity Remediation

A systematic forensic audit across 302 training images and 401 degraded evaluation images revealed three critical bottlenecks that standard panoptic pipelines fail to handle:

1. **Silent EXIF=6 180° Mask Misalignment (8.8% of All Training Segments):**
   - 25 high-resolution training JPEGs carried `EXIF Orientation = 6` (`0x0112`) with pixel arrays rotated 180° relative to their upright ground-truth masks.
   - Standard `cv2.imread()` / `PIL.Image.open()` feeds inverted targets during training, while naive `ImageOps.exif_transpose()` rotates 90° CW and corrupts spatial dimensions.
   - **Solution:** Automated EXIF check combined with a Sobel-edge-to-mask-boundary alignment verifier (`0°` vs `180°`), restoring exact pixel alignment across all 25 affected images with zero false positives.

2. **Severe Distribution Shift (Clean Train → Corrupted Test):**
   - Over 60% of evaluation scenes suffer from severe RGB color casts (`color_cast > 30`), elevated Gaussian/sensor noise, directional motion blur, low-light underexposure, 180° rotations, and 2×2 stitched multi-room mosaics (83 square images).
   - **Solution:** Built a leak-free, within-fold **Deterministic Hard-Val Benchmark** replicating the exact test corruption distribution so local validation correlates directly with real-world degraded performance.

3. **Ultra-Dense Scenes Exceeding Standard Transformer Query Capacities:**
   - Lecture halls and auditoriums contain up to **408 annotated segments** in a single image (27 images > 100 segments), exceeding the default `num_queries = 100/200` in standard Mask2Former checkpoints.
   - **Solution:** Pretrained query-embedding expansion (`100/200 → 300/350` queries with symmetry-breaking Gaussian perturbation `1e-3`) paired with an anchor-free CNN Thing specialist (`YOLO11x-seg`, `max_det = 500`).

---

## 2. Systems Optimization: 200× Faster Panoptic-ID-Map DataLoader

Decoding and resizing 200–408 separate 4K (`3000×4000`) binary RLE masks inside `__getitem__` creates severe CPU bottlenecks and 40–55 GB RAM spikes during 2×2 mosaic augmentation.

By pre-encoding each training image once into a single `int16 (H, W)` **Panoptic ID Map** (`<= 896px`) paired with a compact `int8` category lookup table:
- Every resize, random crop, horizontal flip, 90°/180° rotation, and 4-quadrant mosaic operates on **one 2D array** instead of hundreds of separate binary masks.
- Final `(N, S, S)` binary masks are extracted in a single vectorized NumPy broadcast.
- **Impact:** Peak system RAM dropped from ~53 GB (OOM) to < 6 GB, and per-fold GPU training throughput improved by **6–8×**.

---

## 3. Multi-Architecture Weighted Mask Consensus (WMC)

Standard pixel-level ensembling works for *Stuff* classes but breaks instance boundaries for *Thing* classes. Our **Weighted Mask Consensus (WMC)** algorithm combines four orthogonal pure-vision architectures (`Mask2Former-Swin-L ADE`, `EoMT-DINOv2-L`, `Mask2Former-Swin-L COCO-350Q`, and `YOLO11x-seg`):

1. **Stuff Probability Blending:** Weighted pixel-level averaging of calibrated probability maps across panoptic families, optionally refined with morphological closing.
2. **Thing Instance Clustering:** Same-class candidate masks are greedily clustered via fast bounding-box-screened Mask IoU (`iou_thr`), capping at most one contribution per model source per cluster.
3. **Confidence-Weighted Consensus Masks:** Each cluster fuses into a soft mask weighted by `model_weight × instance_score`, binarized at `mask_bin_thr`, and assigned a normalized consensus score.
4. **Strict Non-Overlapping Panoptic Assembly:** Things are placed in descending consensus order with `min_retention_ratio` pruning to eliminate heavily occluded slivers (which would otherwise become guaranteed False Positives under `IoU > 0.5`), followed by Stuff on remaining unoccupied pixels.
5. **Optuna TPE Post-Processing:** Per-family weights, per-class confidence thresholds, IoU/binarization thresholds, minimum pixel areas, and retention ratios are directly optimized on 5-fold out-of-fold `Hard-Val PQ`.
