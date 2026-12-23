# Task-4 Datavidia 11.0 — Blind Panoptic Segmentation

End-to-end reproducible solution for **Task-4 Datavidia 11.0 (Arkavidia 11.0 — Blind Segmentation)** evaluated with dataset-accumulated **Panoptic Quality (PQ)**.

## Notebooks

- [`Task4_Datavidia11_FastTrack_EndToEnd.ipynb`](./Task4_Datavidia11_FastTrack_EndToEnd.ipynb) — Recommended fast-track championship notebook with Panoptic-ID-Map DataLoader, resumable experiment orchestrator (`EXP-00`–`EXP-08`), and complementary 2-view TTA.
- [`Task4_Datavidia11_Grandmaster_EndToEnd.ipynb`](./Task4_Datavidia11_Grandmaster_EndToEnd.ipynb) — Full synchronized end-to-end notebook.

## Pipeline Overview (`EXP-00` – `EXP-08`)

1. **`EXP-00` Forensic EDA & Leak-Free Split:** Fixes 25 `EXIF=6` 180°-misaligned training images, profiles test corruptions, clusters same-room scenes via ConvNeXt embeddings for 5-Fold `StratifiedGroupKFold`, and builds a deterministic `Hard-Val PQ` benchmark.
2. **`EXP-01` Non-Generative Restoration & Canonicalization:** Adaptive Shades-of-Gray white balance, conditional CLAHE, OpenCV Non-Local Means denoising, 2×2 mosaic seam detector, and 5-fold ConvNeXt-Small 4-way orientation classifier.
3. **`EXP-02` Control Baseline:** Clean-only Mask2Former-Swin-Large baseline to quantify domain shift.
4. **`EXP-03` – `EXP-06` Diverse Pure-Vision Model Families (5-Fold):**
   - `Mask2Former-Swin-Large` (ADE20K Panoptic, expanded to 300 queries)
   - `EoMT-Large` (DINOv2 Pure-ViT, CVPR 2025)
   - `Mask2Former-Swin-Large` (COCO Panoptic, expanded to 350 queries, hi-res)
   - `YOLO11x-seg` (Dense Thing specialist, `max_det=500`)
5. **`EXP-07` Panoptic Consensus Ensemble:** Weighted Mask Consensus (WMC) + Stuff probability blending + Optuna TPE post-processing tuned on OOF `Hard-Val PQ`.
6. **`EXP-08` Stage-2 Semi-Supervised Pseudo-Labeling & Audit:** Competition-data-only self-training, final ensemble, and strict RLE/non-overlap submission verification.

## Usage (Google Colab)

1. Place `task-4-datavidia.zip` (or split `dataset_parts/`) inside `MyDrive/Task4_Datavidia_11/`.
2. Open `Task4_Datavidia11_FastTrack_EndToEnd.ipynb` in Google Colab with an **L4** or **A100 High-RAM** GPU runtime.
3. Click **Runtime → Run all**. All checkpoints, caches, and submissions persist automatically to Google Drive.
