"""
Module 6: Visualisation
Renders point clouds with Open3D, generates figures for the paper/poster.
"""

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import cv2
from modules.depth import SegmentCloud
from typing import List


LABEL_COLORS = {
    "chair": [0.9, 0.3, 0.3],
    "table": [0.3, 0.7, 0.9],
    "desk": [0.2, 0.6, 0.8],
    "sofa": [0.8, 0.5, 0.2],
    "floor": [0.6, 0.6, 0.6],
    "wall": [0.8, 0.8, 0.7],
    "monitor": [0.4, 0.4, 0.9],
    "laptop": [0.3, 0.3, 0.8],
    "person": [0.9, 0.7, 0.3],
    "plant": [0.2, 0.8, 0.3],
    "window": [0.7, 0.9, 0.9],
    "door": [0.7, 0.5, 0.3],
    "default": [0.7, 0.7, 0.7]
}


def clouds_to_o3d(clouds: List[SegmentCloud], use_label_colors=False) -> o3d.geometry.PointCloud:
    all_pts, all_cols = [], []
    for cloud in clouds:
        all_pts.append(cloud.points)
        if use_label_colors:
            color = LABEL_COLORS.get(cloud.label, LABEL_COLORS["default"])
            cols = np.tile(color, (len(cloud.points), 1))
        else:
            cols = cloud.colors
        all_cols.append(cols)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(all_pts))
    pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_cols))
    return pcd


def save_cloud(clouds: List[SegmentCloud], path: str):
    pcd = clouds_to_o3d(clouds)
    o3d.io.write_point_cloud(path, pcd)
    print(f"Saved point cloud → {path}")


def visualise_interactive(clouds: List[SegmentCloud], use_label_colors=False):
    pcd = clouds_to_o3d(clouds, use_label_colors)
    o3d.visualization.draw_geometries(
        [pcd],
        window_name="SceneForge — 3D Scene",
        width=1200, height=800,
        point_show_normal=False
    )


def render_comparison_figure(
    image_rgb: np.ndarray,
    depth_colormap: np.ndarray,
    seg_overlay: np.ndarray,
    clouds_raw: List[SegmentCloud],
    clouds_completed: List[SegmentCloud],
    labels: dict,          # segment_id → label string
    save_path: str = None
):
    fig = plt.figure(figsize=(20, 10))
    fig.patch.set_facecolor('#0f0f18')

    def ax_img(pos, img, title):
        ax = fig.add_subplot(pos)
        ax.imshow(img)
        ax.set_title(title, color='white', fontsize=13, pad=8)
        ax.axis('off')
        ax.set_facecolor('#0f0f18')
        return ax

    ax_img(231, image_rgb, "Input Image")
    ax_img(232, depth_colormap[..., ::-1], "Depth Map (Depth Anything v2)")
    ax_img(233, seg_overlay, "Segments (SAM2)")

    # 3D scatter of raw cloud
    ax_raw = fig.add_subplot(234, projection='3d')
    plot_cloud_3d(ax_raw, clouds_raw, "Partial Point Cloud (lifted)", labels)

    # 3D scatter of completed cloud
    ax_comp = fig.add_subplot(235, projection='3d')
    plot_cloud_3d(ax_comp, clouds_completed, "Completed Cloud (PoinTr/fallback)", labels)

    # Label legend
    ax_leg = fig.add_subplot(236)
    ax_leg.set_facecolor('#0f0f18')
    ax_leg.axis('off')
    patches = []
    for seg_id, label in labels.items():
        color = LABEL_COLORS.get(label, LABEL_COLORS["default"])
        patches.append(mpatches.Patch(color=color, label=f"#{seg_id}: {label}"))
    ax_leg.legend(handles=patches, loc='center', fontsize=11,
                  facecolor='#1a1a2a', edgecolor='#3a3a5a', labelcolor='white',
                  title="Semantic Labels (CLIP + Geometry)", title_fontsize=12)
    ax_leg.set_title("SceneForge — Semantic + Geometric Scene Reconstruction",
                     color='white', fontsize=14, pad=10)

    plt.tight_layout(pad=1.5)

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='#0f0f18')
        print(f"Figure saved → {save_path}")
    plt.show()


def plot_cloud_3d(ax, clouds, title, labels):
    ax.set_facecolor('#0f0f18')
    ax.set_title(title, color='white', fontsize=11)
    ax.tick_params(colors='#5a5a7a')

    for cloud in clouds[:8]:   # limit for speed
        pts = cloud.points
        if len(pts) > 2000:
            idx = np.random.choice(len(pts), 2000, replace=False)
            pts = pts[idx]
        label = labels.get(cloud.id, "")
        color = LABEL_COLORS.get(label, LABEL_COLORS["default"])
        ax.scatter(pts[:, 0], pts[:, 2], -pts[:, 1],
                   c=[color], s=0.3, alpha=0.6)

    ax.set_xlabel('X', color='#7a7a9a')
    ax.set_ylabel('Z (depth)', color='#7a7a9a')
    ax.set_zlabel('Y', color='#7a7a9a')
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
