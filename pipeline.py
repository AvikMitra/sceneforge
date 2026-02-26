"""
SceneForge — Main Pipeline
Single 2D image → Segmented + Labelled + Completed 3D Scene

Usage:
  python pipeline.py --image data/input/scene.jpg
  python pipeline.py --image data/input/scene.jpg --no-completion --interactive
  python pipeline.py --image data/input/scene.jpg --max-complete 5
"""

import argparse
import os
import time
import numpy as np
import cv2
from pathlib import Path

# Remove broken SSL cert path that conda sets on Windows
os.environ.pop("SSL_CERT_FILE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

# Redirect HuggingFace cache to D: drive
_hf_cache = Path(__file__).parent / ".cache" / "huggingface"
_hf_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_cache))


def run(image_path, output_dir, interactive, skip_completion, max_complete):
    os.makedirs(output_dir, exist_ok=True)
    stem = Path(image_path).stem

    print("\n── SceneForge Pipeline ──────────────────────────")

    # Load image
    image_bgr = cv2.imread(image_path)
    assert image_bgr is not None, f"Could not load image: {image_path}"
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    h, w = image_rgb.shape[:2]
    print(f"[1/6] Image loaded: {w}x{h} — {image_path}")

    # Segmentation
    t = time.time()
    from modules.segmentation import load_sam, segment_image, visualise_segments
    print("[2/6] Loading SAM2...")
    generator = load_sam()
    segments = segment_image(image_rgb, generator)
    seg_overlay = visualise_segments(image_rgb, segments)
    cv2.imwrite(f"{output_dir}/{stem}_segments.jpg", cv2.cvtColor(seg_overlay, cv2.COLOR_RGB2BGR))
    print(f"      → {len(segments)} segments ({time.time()-t:.1f}s)")

    # Depth
    t = time.time()
    from modules.depth import load_depth_model, estimate_depth, segments_to_clouds, depth_to_colormap
    print("[3/6] Loading Depth Anything v2...")
    pipe, device = load_depth_model()
    depth = estimate_depth(image_rgb, pipe)
    depth_vis = depth_to_colormap(depth)
    cv2.imwrite(f"{output_dir}/{stem}_depth.jpg", depth_vis)
    clouds = segments_to_clouds(image_rgb, depth, segments)
    print(f"      → {len(clouds)} segment clouds ({time.time()-t:.1f}s)")

    # Semantic labelling
    t = time.time()
    from modules.labelling import load_clip, label_all_segments
    print("[4/6] Loading CLIP...")
    clip_model, clip_proc, clip_device = load_clip(device)
    label_results = label_all_segments(segments, clip_model, clip_proc, clip_device)
    ambiguous = sum(1 for r in label_results if r.ambiguous)
    print(f"      → {len(label_results)} labels, {ambiguous} ambiguous ({time.time()-t:.1f}s)")

    # Geometric disambiguation
    t = time.time()
    from modules.disambiguation import disambiguate_all
    print("[5/6] Geometric disambiguation...")
    resolved = disambiguate_all(label_results, clouds)

    label_map = {r.segment_id: r.label for r in resolved}
    conf_map  = {r.segment_id: r.confidence for r in resolved}
    for cloud in clouds:
        cloud.label = label_map.get(cloud.id, "unknown")
        cloud.confidence = conf_map.get(cloud.id, 0.0)
    print(f"      → {ambiguous} labels refined by geometry ({time.time()-t:.1f}s)")

    print("\n── Scene Summary ────────────────────────────────")
    for r in resolved:
        flag = "✓" if not r.ambiguous else "△"
        clip_was = next((x for x in label_results if x.segment_id == r.segment_id), None)
        changed = clip_was and clip_was.label != r.label
        note = f"  [geo: {clip_was.label} → {r.label}]" if changed else ""
        print(f"  {flag} #{r.segment_id:02d} {r.label:<20} conf={r.confidence:.2f}{note}")

    # Completion — only on high-confidence, large segments
    clouds_completed = clouds
    if not skip_completion:
        t = time.time()
        from modules.completion import load_pointe, complete_clouds
        print(f"\n[6/6] Point cloud completion (top {max_complete} segments)...")

        # Rank by confidence × size — rewards segments that are both certain and substantial
        priority = sorted(
            clouds,
            key=lambda c: conf_map.get(c.id, 0.0) * len(c.points),
            reverse=True
        )[:max_complete]

        confs = [conf_map.get(c.id, 0.0) for c in priority]
        print(f"      → Selected segments: {[c.id for c in priority]}")
        print(f"      → Confidence range: {min(confs):.2f} – {max(confs):.2f}")

        pointe, device = load_pointe(device)
        completed = complete_clouds(priority, pointe, device, segments=segments)
        completed_map = {c.id: c for c in completed}

        # Merge completed back — everything else stays as partial cloud
        clouds_completed = [completed_map.get(c.id, c) for c in clouds]
        print(f"      → Done ({time.time()-t:.1f}s)")

    # Save
    from modules.visualisation import save_cloud
    save_cloud(clouds, f"{output_dir}/{stem}_partial.ply")
    save_cloud(clouds_completed, f"{output_dir}/{stem}_completed.ply")

    from modules.visualisation import render_comparison_figure
    render_comparison_figure(
        image_rgb, depth_vis, seg_overlay,
        clouds, clouds_completed, label_map,
        save_path=f"{output_dir}/{stem}_result.png"
    )

    if interactive:
        from modules.visualisation import visualise_interactive
        print("\nOpening interactive 3D viewer (close window to exit)...")
        visualise_interactive(clouds_completed, use_label_colors=True)

    print(f"\n✓ All outputs saved to: {output_dir}/")
    return clouds_completed, resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SceneForge — 3D Scene Reconstruction")
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="data/output")
    parser.add_argument("--interactive", action="store_true")
    parser.add_argument("--no-completion", action="store_true")
    parser.add_argument("--max-complete", type=int, default=5,
                        help="Max segments to run Point-E on (default: 5)")
    args = parser.parse_args()

    run(args.image, args.output, args.interactive, args.no_completion, args.max_complete)