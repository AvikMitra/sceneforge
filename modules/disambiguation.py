"""
Module 4: Geometric Disambiguation
When CLIP is uncertain, uses depth/geometry priors to resolve the label.
This is the novel contribution of SceneForge.

Rules encode spatial priors:
- High up + small → lamp, picture frame, ceiling light
- Ground plane level + large → floor, table, sofa
- Mid height + near → desk, keyboard, monitor
- Very close + small → cup, mug, bottle, phone
- Far + large + uniform depth → wall, window, door
"""

import numpy as np
from dataclasses import dataclass
from typing import List
from modules.labelling import LabelResult
from modules.depth import SegmentCloud


# Geometric feature vector for a point cloud segment
@dataclass
class GeoFeatures:
    mean_depth: float
    depth_variance: float
    height_in_scene: float    # 0 = bottom, 1 = top (Y is inverted in image space)
    relative_size: float      # fraction of total scene points
    aspect_ratio: float       # width / height of bounding box
    planarity: float          # how flat the surface is (0-1)


def extract_geo_features(cloud: SegmentCloud, scene_total_points: int) -> GeoFeatures:
    pts = cloud.points
    if len(pts) == 0:
        return GeoFeatures(0, 0, 0.5, 0, 1, 0)

    mean_depth = float(np.mean(pts[:, 2]))
    depth_var = float(np.var(pts[:, 2]))

    # Y in camera space: smaller Y = higher in image = higher in scene
    y_vals = pts[:, 1]
    y_min, y_max = y_vals.min(), y_vals.max()
    y_range = y_max - y_min if y_max != y_min else 1
    height_in_scene = float(1.0 - (np.mean(y_vals) - y_min) / y_range)

    x_vals = pts[:, 0]
    aspect = float((x_vals.max() - x_vals.min()) / max(y_range, 1e-6))

    relative_size = len(pts) / max(scene_total_points, 1)

    # Planarity via PCA: if smallest eigenvalue is tiny, the surface is flat
    if len(pts) > 10:
        centered = pts - pts.mean(axis=0)
        cov = np.cov(centered.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.sort(eigvals)
        planarity = float(1.0 - eigvals[0] / (eigvals[2] + 1e-9))
    else:
        planarity = 0.0

    return GeoFeatures(mean_depth, depth_var, height_in_scene, relative_size, aspect, planarity)


# Soft scoring — returns dict of {label: geometric_score}
def geometric_scores(features: GeoFeatures, candidates: List[tuple]) -> dict:
    scores = {}
    f = features

    for label, clip_score in candidates:
        geo = 0.0

        if label in ["lamp", "ceiling light", "picture frame"]:
            geo += f.height_in_scene * 0.8
            geo += (1 - f.relative_size) * 0.3

        if label in ["floor", "road", "sidewalk"]:
            geo += (1 - f.height_in_scene) * 0.9
            geo += f.planarity * 0.5
            geo += f.relative_size * 0.4

        if label in ["wall", "window", "door"]:
            geo += f.planarity * 0.7
            geo += f.relative_size * 0.4
            geo += (1 - abs(f.aspect_ratio - 0.5)) * 0.3

        if label in ["table", "desk"]:
            geo += (0.5 - abs(f.height_in_scene - 0.45)) * 1.0
            geo += f.planarity * 0.6

        if label in ["cup", "mug", "bottle", "phone", "mouse"]:
            geo += (1 - f.relative_size) * 0.7
            geo += (1 - f.mean_depth / 5.0) * 0.4   # tends to be near

        if label in ["monitor", "TV", "laptop"]:
            geo += (0.5 - abs(f.height_in_scene - 0.55)) * 0.8
            geo += (1 - f.planarity) * 0.3   # slightly angled

        if label in ["chair", "sofa", "couch"]:
            geo += (0.5 - abs(f.height_in_scene - 0.4)) * 0.7
            geo += f.relative_size * 0.3

        scores[label] = max(geo, 0.0)

    return scores


def disambiguate(
    label_result: LabelResult,
    cloud: SegmentCloud,
    scene_total_points: int,
    geo_weight: float = 0.4
) -> LabelResult:
    if not label_result.ambiguous:
        return label_result   # CLIP is confident, trust it

    features = extract_geo_features(cloud, scene_total_points)
    geo = geometric_scores(features, label_result.top3)

    # Combine CLIP score and geometric score
    combined = {}
    for label, clip_score in label_result.top3:
        g = geo.get(label, 0.0)
        combined[label] = (1 - geo_weight) * clip_score + geo_weight * g

    best = max(combined, key=combined.get)
    new_conf = combined[best]

    return LabelResult(
        segment_id=label_result.segment_id,
        label=best,
        confidence=new_conf,
        top3=label_result.top3,
        ambiguous=False
    )


def disambiguate_all(
    label_results: List[LabelResult],
    clouds: List[SegmentCloud],
    geo_weight: float = 0.4
) -> List[LabelResult]:
    cloud_map = {c.id: c for c in clouds}
    total_pts = sum(len(c.points) for c in clouds)

    resolved = []
    for lr in label_results:
        cloud = cloud_map.get(lr.segment_id)
        if cloud is None:
            resolved.append(lr)
            continue
        resolved.append(disambiguate(lr, cloud, total_pts, geo_weight))

    return resolved
