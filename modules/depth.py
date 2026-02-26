"""
Module 2: Depth + Point Cloud
Uses Depth Anything v2 Metric to get per-pixel depth,
then lifts each segment to a 3D point cloud.
"""

import numpy as np
import torch
import cv2
from dataclasses import dataclass
from typing import List, Optional
from modules.segmentation import Segment


@dataclass
class SegmentCloud:
    id: int
    points: np.ndarray     # N x 3 (X, Y, Z)
    colors: np.ndarray     # N x 3 (R, G, B) 0-1
    label: str = ""
    confidence: float = 0.0


def load_depth_model(device=None):
    import os
    # SAM2/Hydra initialisation can re-introduce SSL_CERT_FILE pointing to a
    # non-existent conda cert bundle, which breaks httpx inside transformers.
    # Remove it right before any HuggingFace network call so the system SSL
    # store is used instead.
    os.environ.pop("SSL_CERT_FILE", None)
    os.environ.pop("REQUESTS_CA_BUNDLE", None)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    from transformers import pipeline
    pipe = pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf",
        device=0 if device == "cuda" else -1
    )
    return pipe, device


def estimate_depth(image_rgb: np.ndarray, pipe) -> np.ndarray:
    from PIL import Image
    pil = Image.fromarray(image_rgb)
    result = pipe(pil)
    depth = np.array(result["predicted_depth"].squeeze())

    # Resize to match image dims
    h, w = image_rgb.shape[:2]
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    return depth.astype(np.float32)


# Assume a reasonable pinhole camera if we don't know real intrinsics
def default_intrinsics(h, w):
    fx = fy = w * 0.85   # rough focal length
    cx, cy = w / 2, h / 2
    return fx, fy, cx, cy


def lift_to_cloud(
    image_rgb: np.ndarray,
    depth: np.ndarray,
    mask: Optional[np.ndarray] = None,
    intrinsics: Optional[tuple] = None,
    max_depth: float = 10.0
) -> tuple[np.ndarray, np.ndarray]:
    h, w = depth.shape
    fx, fy, cx, cy = intrinsics or default_intrinsics(h, w)

    u, v = np.meshgrid(np.arange(w), np.arange(h))
    valid = depth > 0.1
    if mask is not None:
        valid &= mask
    valid &= depth < max_depth

    Z = depth[valid]
    X = (u[valid] - cx) * Z / fx
    Y = (v[valid] - cy) * Z / fy

    points = np.stack([X, Y, Z], axis=1)
    colors = image_rgb[valid].astype(np.float32) / 255.0

    return points, colors


def segments_to_clouds(
    image_rgb: np.ndarray,
    depth: np.ndarray,
    segments: List[Segment],
    min_points: int = 100
) -> List[SegmentCloud]:
    clouds = []
    for seg in segments:
        pts, cols = lift_to_cloud(image_rgb, depth, mask=seg.mask)
        if len(pts) < min_points:
            continue
        clouds.append(SegmentCloud(
            id=seg.id,
            points=pts,
            colors=cols
        ))
    return clouds


def depth_to_colormap(depth: np.ndarray) -> np.ndarray:
    norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_PLASMA)
