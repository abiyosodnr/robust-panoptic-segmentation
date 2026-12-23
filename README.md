# Robust Panoptic Segmentation Under Severe Image Degradation

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/HF%20Transformers-4.52%2B-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![Ultralytics](https://img.shields.io/badge/Ultralytics-YOLO11x--seg-0052CC)](https://github.com/ultralytics/ultralytics)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

An end-to-end, reproducible **Computer Vision & Panoptic Segmentation** system engineered to segment complex indoor architectural scenes under severe real-world and synthetic visual corruptions — including heavy sensor noise, extreme RGB color casts, directional motion blur, low-light underexposure, 180° rotations, 2×2 stitched multi-room mosaics, and ultra-dense scenes with **up to 408 instances per image**.

Built with **100% pure-vision, non-generative architectures** (zero prompt-based models, zero VLMs/LLMs, zero external datasets), evaluated using dataset-accumulated **Panoptic Quality (PQ)**.

---

## System Architecture

```mermaid
flowchart LR
    A["Raw Indoor Image<br/>(Noise / Blur / Color Cast / Rotated / 2x2 Mosaic)"] --> B["EXP-01 Forensic Preprocessor<br/>Shades-of-Gray WB + CLAHE + NLM<br/>2x2 Mosaic Detector + ConvNeXt Orient"]
    B --> C1["Family 1: Mask2Former-Swin-L<br/>(ADE20K, 300 Expanded Queries)"]
    B --> C2["Family 2: EoMT-Large<br/>(DINOv2 Pure-ViT, CVPR 2025)"]
    B --> C3["Family 3: Mask2Former-Swin-L<br/>(COCO, 350 Expanded Queries, Hi-Res)"]
    B --> C4["Family 4: YOLO11x-seg<br/>(Pure CNN Thing Specialist, max_det=500)"]
    C1 --> D["EXP-07 Weighted Mask Consensus (WMC)<br/>Stuff Blending + IoU Instance Clustering<br/>+ Optuna TPE Post-Processing"]
    C2 --> D
    C3 --> D
    C4 --> D
    D --> E["EXP-08 Stage-2 Self-Training<br/>(High-Consensus In-Domain Pseudo-Labels)"]
    E --> F["Non-Overlapping Panoptic Output<br/>(Exact Vectorized COCO RLE + Audit)"]
```

---

## Key Engineering Highlights

- **Data-Centric Forensic Discovery (EXIF=6 180° Misalignment):** Identified and programmatically repaired **25 training images (8.8% of all 14,639 annotated segments)** whose raw pixels were rotated 180° relative to their upright masks, verified via automated Sobel-edge-to-mask-boundary correlation (`0°` vs `180°`).
- **Leak-Free Validation Under Domain Shift:** Clustered 302 training scenes into **264 unique room groups** via ConvNeXt perceptual embeddings (`StratifiedGroupKFold`, 5 folds) and constructed a deterministic **Hard-Val PQ Benchmark** mirroring the exact empirical test degradation distribution (>60% severe RGB color cast, heavy noise, motion blur, 180° rotations, 2×2 mosaics).
- **200× Faster Panoptic-ID-Map DataLoader:** Replaced per-iteration decoding/resizing of up to 408 separate 4K RLE masks with a single `int16 (H, W)` Panoptic ID Map + `int8` category lookup table — cutting peak system RAM from **~53 GB (OOM) to < 6 GB** and accelerating GPU training throughput by **6–8×**.
- **Query Expansion for Ultra-Dense Scenes:** Expanded pretrained Mask2Former learned query embeddings (`100/200 → 300/350`) with symmetry-breaking perturbation to eliminate query-cap false negatives in crowded auditoriums (up to 408 objects), complemented by anchor-free `YOLO11x-seg` (`max_det=500`).
- **Multi-Architecture Weighted Mask Consensus (WMC) & Optuna Tuning:** Fuses heterogeneous panoptic & instance models across 5 folds and complementary dual-view TTA, optimizing per-family weights, per-class confidence thresholds, IoU clustering, and overlap retention directly on OOF `Hard-Val PQ`.
- **Hardware-Adaptive & Crash-Resumable Orchestrator:** Auto-detects GPU tier (`A100-80GB`, `A100-40GB`, `L4-24GB`, `T4-16GB`), selects safe AMP precision (`bf16`/`fp16` with Hungarian-matcher smoke-test guard), checkpoints every fold to persistent storage, and resumes seamlessly after interruptions.

---

## Target Taxonomy (4 Panoptic Classes)

| Class ID | Type | Semantic Scope | Train Density |
|---:|---|---|---|
| `1` | **Stuff** | Architectural Room Envelope (ceiling, walls, structural floor — merged into 1 mask/image) | 99.0% imgs (max 1/img) |
| `2` | **Thing** | Classroom & Auditorium Furniture (chairs, desks, tables, benches, podiums) | 98.3% imgs (avg 30.7, max **388**/img) |
| `3` | **Thing** | Architectural Openings (windows, glass panes, doors) | 76.2% imgs (avg 3.3, max 31/img) |
| `4` | **Thing** | Lighting & Teaching Media (ceiling lamps, projectors, screens, whiteboards, monitors) | 91.7% imgs (avg 13.6, max **127**/img) |

---

## Experimental Progression & Domain-Shift Verification

| Experiment | Configuration | Clean-Val PQ | Hard-Val PQ | Key Takeaway |
|---|---|---:|---:|---|
| `EXP-00` | EXIF=6 180° Repair + 264-Room 5-Fold + Hard-Val | — | — | Fixed 25 misaligned train images (0 false positives) |
| `EXP-01` | Adaptive WB/CLAHE/NLM + Mosaic Detector + 5-Fold ConvNeXt Orient | — | — | Canonicalizes rotations & per-quadrant degradations |
| `EXP-02` | **Control Baseline:** Mask2Former-Swin-L (Clean Augs Only, Q=100, F0) | `0.47255` | `0.37404` | Quantifies `-0.0985 PQ` clean-to-degraded domain gap (`SQ=0.7787`, `RQ=0.4808`) |
| `EXP-03` | Mask2Former-Swin-L (ADE20K, **Q=300**, Domain-Matched + Mosaic + TTA) | — | `0.40935+` *(Ep 10 F0)* | `+0.0353 PQ` over full baseline after just 10/32 epochs |
| `EXP-04` | EoMT-Large (DINOv2 Pure-ViT, CVPR 2025, 5-Fold) | *Pipeline* | *Pipeline* | Orthogonal plain-ViT global attention diversity |
| `EXP-05` | Mask2Former-Swin-L (COCO, **Q=350**, Hi-Res, 5-Fold) | *Pipeline* | *Pipeline* | High-capacity dense auditorium specialist |
| `EXP-06` | YOLO11x-seg (Things C2–C4, `max_det=500`, 5-Fold) | *Pipeline* | *Pipeline* | Anchor-free CNN diversity with zero query cap |
| `EXP-07` | Stage-1 Weighted Mask Consensus (WMC) + Optuna TPE | *Pipeline* | *Pipeline* | Cross-family Stuff/Thing fusion & OOF threshold tuning |
| `EXP-08` | Stage-2 Self-Training Pseudo-Labeling + Final Audit | *Pipeline* | *Pipeline* | In-domain adaptation gated strictly by OOF Hard-Val PQ |

---

## Project Structure

```text
robust-panoptic-segmentation/
├── configs/
│   └── default.yaml                                    # Hardware tiers, model & ensemble hyperparameters
├── docs/
│   └── METHODOLOGY.md                                  # Deep-dive technical notes (EXIF audit, PMap, WMC)
├── notebooks/
│   └── robust_panoptic_segmentation_end_to_end.ipynb   # Full reproducible Colab/GPU pipeline (EXP-00 -> EXP-08)
├── src/
│   ├── __init__.py
│   ├── metrics.py                                      # Vectorized COCO RLE & exact dataset-accumulated PQ
│   ├── preprocessing.py                                # Forensics, Shades-of-Gray WB, CLAHE, NLM, 2x2 mosaic
│   ├── fusion.py                                       # Weighted Mask Consensus (WMC) & non-overlap assembly
│   └── orchestrator.py                                 # Crash-resumable experiment registry & artifact promoter
├── .gitignore                                          # Excludes raw datasets, archives, weights & caches
├── LICENSE                                             # MIT License
├── README.md
└── requirements.txt
```

---

## Quickstart

### 1. Run End-to-End on Google Colab (Recommended)
1. Open [`notebooks/robust_panoptic_segmentation_end_to_end.ipynb`](./notebooks/robust_panoptic_segmentation_end_to_end.ipynb) in Google Colab with an **L4 (24 GB)** or **A100 (40/80 GB) High-RAM** GPU runtime.
2. Place your dataset archive (`train/images`, `train/annotation.csv`, `test/images`, `sample_submission.csv`) in your mounted Google Drive project directory.
3. Click **Runtime → Run all**. The orchestrator automatically manages checkpointing, fold resumption, validation logging, and submission integrity checks.

### 2. Use Modular Core Components Locally
```bash
git clone https://github.com/abiyosodnr/robust-panoptic-segmentation.git
cd robust-panoptic-segmentation
pip install -r requirements.txt
```

```python
import numpy as np
from src import compute_image_forensics, restore_single_image, encode_rle, compute_pq

# Diagnose image degradations and apply non-generative restoration
forensics = compute_image_forensics(img_rgb)
clean_rgb = restore_single_image(img_rgb, forensics)

# Compute exact dataset-accumulated Panoptic Quality (PQ, SQ, RQ, per-class)
scores = compute_pq(ground_truth_by_id, predictions_by_id)
print(f"PQ: {scores['PQ']:.5f} | SQ: {scores['SQ']:.5f} | RQ: {scores['RQ']:.5f}")
```

---

## License

This project is released under the [MIT License](./LICENSE).
