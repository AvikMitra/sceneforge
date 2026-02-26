"""
Module 1: Segmentation
Uses SAM2 to extract per-object masks from a single image.
"""

import numpy as np
import torch
import cv2
from PIL import Image
from dataclasses import dataclass
from typing import List


@dataclass
class Segment:
    id: int
    mask: np.ndarray       # H x W bool
    bbox: tuple            # x, y, w, h
    area: int
    crop: np.ndarray       # cropped RGB region


def load_sam(checkpoint="checkpoints/sam2_hiera_large.pt", device=None):
    import os
    from sam2.build_sam import build_sam2
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

    if not os.path.exists(checkpoint):
        raise FileNotFoundError(
            f"SAM2 checkpoint not found: {checkpoint}\n"
            "Run: python setup_models.py   to download it."
        )

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    # The wrapper sam2_hiera_l.yaml is a single-line path reference, not a real
    # Hydra config. Pass the actual config so Hydra resolves it correctly.
    model = build_sam2("configs/sam2/sam2_hiera_l.yaml", checkpoint, device=device)
    generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=32,
        pred_iou_thresh=0.88,
        stability_score_thresh=0.95,
        min_mask_region_area=500
    )
    return generator


def segment_image(image_rgb: np.ndarray, generator) -> List[Segment]:
    raw = generator.generate(image_rgb)

    # Sort by area descending, skip tiny fragments
    raw = sorted(raw, key=lambda x: x["area"], reverse=True)

    segments = []
    for i, m in enumerate(raw):
        mask = m["segmentation"].astype(bool)
        x, y, w, h = m["bbox"]
        x, y, w, h = int(x), int(y), int(w), int(h)

        # Extract masked crop with white background
        crop = image_rgb[y:y+h, x:x+w].copy()
        mask_crop = mask[y:y+h, x:x+w]
        crop[~mask_crop] = 255

        segments.append(Segment(
            id=i,
            mask=mask,
            bbox=(x, y, w, h),
            area=m["area"],
            crop=crop
        ))

    return segments


def visualise_segments(image_rgb: np.ndarray, segments: List[Segment], max_show=10) -> np.ndarray:
    overlay = image_rgb.copy()
    colors = [
        (255, 100, 100), (100, 255, 100), (100, 100, 255),
        (255, 255, 100), (255, 100, 255), (100, 255, 255),
        (255, 180, 50), (180, 50, 255), (50, 255, 180), (200, 200, 50)
    ]
    for seg in segments[:max_show]:
        color = colors[seg.id % len(colors)]
        overlay[seg.mask] = (np.array(overlay[seg.mask]) * 0.5 + np.array(color) * 0.5).astype(np.uint8)
        x, y, w, h = seg.bbox
        cv2.rectangle(overlay, (x, y), (x+w, y+h), color, 2)
        cv2.putText(overlay, str(seg.id), (x+4, y+18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return overlay
