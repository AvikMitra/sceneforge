"""
Module 5: Point Cloud Completion
Uses PoinTr to complete occluded geometry per object.
Falls back to simple surface normals + mirroring if PoinTr unavailable.
"""

import numpy as np
import torch
from modules.depth import SegmentCloud
from typing import List


def load_pointr(checkpoint="checkpoints/PoinTr_ShapeNet55.pth", device=None):
    """
    Load PoinTr model. If checkpoint not available, returns None
    and the pipeline uses the fallback completer.
    Clone PoinTr: https://github.com/yuxumin/PoinTr
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        import sys
        sys.path.insert(0, "PoinTr")
        from models.PoinTr import PoinTr
        from utils.config import cfg_from_yaml_file

        cfg = cfg_from_yaml_file("PoinTr/cfgs/ShapeNet55_models/PoinTr.yaml")
        model = PoinTr(cfg.model)
        state = torch.load(checkpoint, map_location=device)
        model.load_state_dict(state["model"])
        model.to(device).eval()
        print("PoinTr loaded.")
        return model, device
    except Exception as e:
        print(f"PoinTr not available ({e}). Using fallback completer.")
        return None, device


def normalise_cloud(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    centroid = points.mean(axis=0)
    centered = points - centroid
    scale = np.max(np.linalg.norm(centered, axis=1))
    return centered / scale, centroid, scale


def sample_points(points: np.ndarray, n: int) -> np.ndarray:
    if len(points) >= n:
        idx = np.random.choice(len(points), n, replace=False)
    else:
        idx = np.random.choice(len(points), n, replace=True)
    return points[idx]


def complete_with_pointr(points: np.ndarray, model, device: str, n_input=2048) -> np.ndarray:
    norm_pts, centroid, scale = normalise_cloud(points)
    sampled = sample_points(norm_pts, n_input)

    tensor = torch.tensor(sampled, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        _, completed = model(tensor)

    out = completed[0].cpu().numpy()
    return out * scale + centroid


def complete_fallback(points: np.ndarray, n_output=4096) -> np.ndarray:
    """
    Simple fallback: reflect the visible surface to estimate back face,
    add Gaussian noise to simulate surface uncertainty.
    Not as good as PoinTr but runs without any model weights.
    """
    centroid = points.mean(axis=0)

    # Find principal axis via PCA
    centered = points - centroid
    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]   # smallest variance = surface normal

    # Reflect across the plane defined by the normal
    reflected = centered - 2 * np.outer(centered.dot(normal), normal)
    reflected += centroid

    # Add small noise to reflected points
    noise = np.random.randn(*reflected.shape) * 0.02 * np.std(points)
    reflected += noise

    combined = np.vstack([points, reflected])
    return sample_points(combined, n_output)


def complete_clouds(
    clouds: List[SegmentCloud],
    pointr_model=None,
    device: str = "cpu"
) -> List[SegmentCloud]:
    completed = []
    for cloud in clouds:
        if len(cloud.points) < 50:
            completed.append(cloud)
            continue

        if pointr_model is not None:
            try:
                new_pts = complete_with_pointr(cloud.points, pointr_model, device)
            except Exception as e:
                print(f"PoinTr failed on segment {cloud.id}: {e}. Using fallback.")
                new_pts = complete_fallback(cloud.points)
        else:
            new_pts = complete_fallback(cloud.points)

        # Extend colors for new points by nearest-neighbour from original
        from scipy.spatial import KDTree
        tree = KDTree(cloud.points)
        _, idx = tree.query(new_pts)
        new_colors = cloud.colors[idx % len(cloud.colors)]

        completed.append(SegmentCloud(
            id=cloud.id,
            points=new_pts,
            colors=new_colors,
            label=cloud.label,
            confidence=cloud.confidence
        ))

    return completed
