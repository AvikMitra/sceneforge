"""
SceneForge — Evaluation
Runs the pipeline on a test set and measures:
- Semantic accuracy (CLIP alone vs CLIP + geometry)
- Ambiguity resolution rate
- Point cloud completeness (Chamfer Distance, if ground truth available)

Usage:
  python evaluate.py --input data/test/ --labels data/test/labels.json
"""

import argparse
import json
import os
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm


def chamfer_distance(a: np.ndarray, b: np.ndarray, sample=2000) -> float:
    from scipy.spatial import KDTree
    if len(a) > sample:
        a = a[np.random.choice(len(a), sample, replace=False)]
    if len(b) > sample:
        b = b[np.random.choice(len(b), sample, replace=False)]

    tree_b = KDTree(b)
    tree_a = KDTree(a)
    d_ab = tree_b.query(a)[0].mean()
    d_ba = tree_a.query(b)[0].mean()
    return float((d_ab + d_ba) / 2)


def evaluate_image(image_path, gt_labels, models):
    image_rgb = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)

    from modules.segmentation import segment_image, visualise_segments
    from modules.depth import estimate_depth, segments_to_clouds
    from modules.labelling import label_all_segments
    from modules.disambiguation import disambiguate_all

    segments = segment_image(image_rgb, models["sam"])
    depth = estimate_depth(image_rgb, models["depth_pipe"])
    clouds = segments_to_clouds(image_rgb, depth, segments)

    # CLIP only
    labels_clip = label_all_segments(segments, models["clip"], models["clip_proc"], models["clip_device"])

    # CLIP + geometry
    labels_geo = disambiguate_all(labels_clip, clouds)

    metrics = {
        "n_segments": len(segments),
        "n_ambiguous": sum(1 for l in labels_clip if l.ambiguous),
        "clip_correct": 0,
        "geo_correct": 0,
        "geo_changed": 0
    }

    for lc, lg in zip(labels_clip, labels_geo):
        seg_id = lc.segment_id
        gt = gt_labels.get(str(seg_id))
        if gt is None:
            continue
        if lc.label == gt:
            metrics["clip_correct"] += 1
        if lg.label == gt:
            metrics["geo_correct"] += 1
        if lc.label != lg.label:
            metrics["geo_changed"] += 1

    return metrics


def run_eval(input_dir, labels_path, output_path="results/eval_results.json"):
    os.makedirs("results", exist_ok=True)

    # Load models once
    from modules.segmentation import load_sam
    from modules.depth import load_depth_model
    from modules.labelling import load_clip

    models = {}
    models["sam"] = load_sam()
    models["depth_pipe"], models["device"] = load_depth_model()
    models["clip"], models["clip_proc"], models["clip_device"] = load_clip(models["device"])

    # Load ground truth labels
    with open(labels_path) as f:
        all_gt = json.load(f)

    images = sorted(Path(input_dir).glob("*.jpg")) + sorted(Path(input_dir).glob("*.png"))
    all_metrics = []

    for img_path in tqdm(images, desc="Evaluating"):
        gt = all_gt.get(img_path.name, {})
        m = evaluate_image(str(img_path), gt, models)
        m["image"] = img_path.name
        all_metrics.append(m)
        print(f"  {img_path.name}: CLIP={m['clip_correct']}, GEO={m['geo_correct']}, changed={m['geo_changed']}")

    # Aggregate
    total_labeled = sum(m["n_segments"] for m in all_metrics)
    clip_acc = sum(m["clip_correct"] for m in all_metrics) / max(total_labeled, 1)
    geo_acc  = sum(m["geo_correct"] for m in all_metrics) / max(total_labeled, 1)
    amb_rate = sum(m["n_ambiguous"] for m in all_metrics) / max(total_labeled, 1)
    changed  = sum(m["geo_changed"] for m in all_metrics)

    summary = {
        "n_images": len(all_metrics),
        "n_segments_total": total_labeled,
        "ambiguity_rate": round(amb_rate, 3),
        "clip_accuracy": round(clip_acc, 3),
        "geo_accuracy": round(geo_acc, 3),
        "improvement": round(geo_acc - clip_acc, 3),
        "labels_changed_by_geometry": changed,
        "per_image": all_metrics
    }

    with open(output_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n── Evaluation Results ───────────────────────────")
    print(f"  Images evaluated:      {summary['n_images']}")
    print(f"  Total segments:        {summary['n_segments_total']}")
    print(f"  Ambiguity rate:        {summary['ambiguity_rate']:.1%}")
    print(f"  CLIP-only accuracy:    {summary['clip_accuracy']:.1%}")
    print(f"  Geo-disambig accuracy: {summary['geo_accuracy']:.1%}")
    print(f"  Improvement:           +{summary['improvement']:.1%}")
    print(f"\nSaved to {output_path}")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--labels", required=True)
    parser.add_argument("--output", default="results/eval_results.json")
    args = parser.parse_args()

    run_eval(args.input, args.labels, args.output)
