"""Robust Panoptic Segmentation — Modular Core Package."""

from .metrics import encode_rle, decode_rle, compute_pq
from .preprocessing import (
    compute_image_forensics,
    adaptive_color_and_exposure_norm,
    restore_single_image,
    detect_is_2x2_mosaic,
)
from .fusion import (
    cluster_and_fuse_things,
    assemble_panoptic_segments,
    enforce_non_overlap_and_encode,
)
from .orchestrator import ExperimentOrchestrator

__all__ = [
    "encode_rle",
    "decode_rle",
    "compute_pq",
    "compute_image_forensics",
    "adaptive_color_and_exposure_norm",
    "restore_single_image",
    "detect_is_2x2_mosaic",
    "cluster_and_fuse_things",
    "assemble_panoptic_segments",
    "enforce_non_overlap_and_encode",
    "ExperimentOrchestrator",
]
