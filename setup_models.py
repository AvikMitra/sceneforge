#!/usr/bin/env python3
"""
Downloads all required model checkpoints.
Run this once before using SceneForge: python setup_models.py
"""

import os
import subprocess
from pathlib import Path

os.makedirs("checkpoints", exist_ok=True)


def run(cmd):
    print(f"  $ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def download_sam2():
    path = "checkpoints/sam2_hiera_large.pt"
    if Path(path).exists():
        print("[SAM2] Already downloaded.")
        return
    print("[SAM2] Downloading sam2_hiera_large.pt...")
    run(f"wget -q --show-progress -O {path} "
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt")

    # Install SAM2 package
    if not Path("sam2").exists():
        run("git clone https://github.com/facebookresearch/segment-anything-2.git sam2")
        run("pip install -e sam2 -q")
    print("[SAM2] Done.")


def download_pointr():
    if Path("PoinTr").exists():
        print("[PoinTr] Repo already cloned.")
    else:
        print("[PoinTr] Cloning PoinTr...")
        run("git clone https://github.com/yuxumin/PoinTr.git")
        run("pip install -r PoinTr/requirements.txt -q")

    path = "checkpoints/PoinTr_ShapeNet55.pth"
    if Path(path).exists():
        print("[PoinTr] Checkpoint already downloaded.")
        return
    print("[PoinTr] Downloading checkpoint (~400MB)...")
    # Google Drive file
    run(f"pip install gdown -q && gdown --id 1Xy6wZjgJNhOYe3wDA_-bT8iID3tECf2v -O {path}")
    print("[PoinTr] Done.")


def verify_hf_models():
    print("[HuggingFace] Pre-caching Depth Anything v2 + CLIP (will download on first use)...")
    from transformers import pipeline, CLIPModel, CLIPProcessor

    print("  Depth Anything v2...")
    pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf")

    print("  CLIP ViT-L/14...")
    CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
    CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

    print("[HuggingFace] Done.")


if __name__ == "__main__":
    print("── SceneForge Model Setup ───────────────────────\n")
    download_sam2()
    download_pointr()
    verify_hf_models()
    print("\n✓ All models ready. Run: python pipeline.py --image <your_image.jpg>")
