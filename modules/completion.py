"""
Module 5: Point Cloud Completion
Uses Point-E (image-conditioned, open source, runs locally) to complete
per-object point clouds. Falls back to surface reflection if unavailable.

Install: git clone https://github.com/openai/point-e && pip install -e point-e
"""

import time
import numpy as np
import torch
from PIL import Image
from typing import List
from modules.depth import SegmentCloud


def load_pointe(device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    try:
        from point_e.models.download import load_checkpoint
        from point_e.models.configs import MODEL_CONFIGS, model_from_config
        from point_e.diffusion.configs import DIFFUSION_CONFIGS, diffusion_from_config
        from point_e.diffusion.sampler import PointCloudSampler

        print("Loading Point-E (image → point cloud)...")

        base_model = model_from_config(MODEL_CONFIGS["base40M"], device)
        base_model.eval()
        base_diffusion = diffusion_from_config(DIFFUSION_CONFIGS["base40M"])
        base_model.load_state_dict(load_checkpoint("base40M", device))

        up_model = model_from_config(MODEL_CONFIGS["upsample"], device)
        up_model.eval()
        up_diffusion = diffusion_from_config(DIFFUSION_CONFIGS["upsample"])
        up_model.load_state_dict(load_checkpoint("upsample", device))

        sampler = PointCloudSampler(
            device=device,
            models=[base_model, up_model],
            diffusions=[base_diffusion, up_diffusion],
            num_points=[1024, 4096 - 1024],
            aux_channels=["R", "G", "B"],
            guidance_scale=[3.0, 3.0],
            model_kwargs_key_filter=("images", ""),
        )

        print("Point-E loaded.")
        return sampler, device

    except Exception as e:
        print(f"Point-E not available ({e}). Using fallback completer.")
        return None, device


def complete_with_pointe(crop_rgb: np.ndarray, sampler, original_pts: np.ndarray, original_cols: np.ndarray):
    pil = Image.fromarray(crop_rgb).resize((256, 256))

    samples = None
    for s in sampler.sample_batch_progressive(
        batch_size=1,
        model_kwargs=dict(images=[pil])
    ):
        samples = s

    pc = sampler.output_to_point_clouds(samples)[0]
    pts = pc.coords.T   # N x 3, normalised

    centroid = original_pts.mean(axis=0)
    scale = np.max(np.linalg.norm(original_pts - centroid, axis=1)) + 1e-8
    pts_world = pts * scale + centroid

    cols = np.stack([
        pc.channels["R"],
        pc.channels["G"],
        pc.channels["B"]
    ], axis=1).clip(0, 1)

    return pts_world, cols


def complete_fallback(points: np.ndarray, colors: np.ndarray, n_output=4096):
    centroid = points.mean(axis=0)
    centered = points - centroid
    _, eigvecs = np.linalg.eigh(np.cov(centered.T))
    normal = eigvecs[:, 0]

    reflected = centered - 2 * np.outer(centered.dot(normal), normal)
    reflected += centroid
    reflected += np.random.randn(*reflected.shape) * 0.015 * np.std(points)

    combined_pts = np.vstack([points, reflected])
    combined_cols = np.vstack([colors, colors])

    if len(combined_pts) > n_output:
        idx = np.random.choice(len(combined_pts), n_output, replace=False)
        return combined_pts[idx], combined_cols[idx]

    return combined_pts, combined_cols


def complete_clouds(
    clouds: List[SegmentCloud],
    pointe_sampler=None,
    device: str = "cpu",
    segments=None
) -> List[SegmentCloud]:
    seg_map = {s.id: s for s in segments} if segments else {}
    completed = []
    total = len(clouds)

    for i, cloud in enumerate(clouds):
        label = cloud.label or f"seg_{cloud.id}"
        prefix = f"  [{i+1}/{total}] #{cloud.id} {label:<18}"

        if len(cloud.points) < 50:
            print(f"{prefix} skipped (too small)")
            completed.append(cloud)
            continue

        t = time.time()
        try:
            if pointe_sampler is not None and cloud.id in seg_map:
                print(f"{prefix} running Point-E...", end="", flush=True)
                new_pts, new_cols = complete_with_pointe(
                    seg_map[cloud.id].crop,
                    pointe_sampler,
                    cloud.points,
                    cloud.colors
                )
                print(f" done ({time.time()-t:.0f}s) → {len(new_pts)} pts")
            else:
                print(f"{prefix} fallback...", end="", flush=True)
                new_pts, new_cols = complete_fallback(cloud.points, cloud.colors)
                print(f" done ({time.time()-t:.1f}s)")
        except Exception as e:
            print(f" failed ({e}), using fallback")
            new_pts, new_cols = complete_fallback(cloud.points, cloud.colors)

        completed.append(SegmentCloud(
            id=cloud.id,
            points=new_pts,
            colors=new_cols,
            label=cloud.label,
            confidence=cloud.confidence
        ))

    return completed