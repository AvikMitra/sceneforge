#!/usr/bin/env python3
"""
Downloads all required model checkpoints.
Run this once before using SceneForge: python setup_models.py
"""

import os
import subprocess
from pathlib import Path

# Remove broken SSL cert path that conda sets on Windows
os.environ.pop("SSL_CERT_FILE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

# Redirect HuggingFace cache to project drive
_hf_cache = Path(__file__).parent / ".cache" / "huggingface"
_hf_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_cache))

os.makedirs("checkpoints", exist_ok=True)


def run(cmd):
    print(f"  $ {cmd}")
    subprocess.run(cmd, shell=True, check=True)


def download_file(url: str, dest: str):
    """Cross-platform file download using Python's standard library."""
    import urllib.request
    print(f"  Downloading {url}")
    print(f"  → {dest}")
    def _progress(count, block_size, total_size):
        if total_size > 0:
            pct = min(100, count * block_size * 100 // total_size)
            print(f"\r  {pct}%", end="", flush=True)
    urllib.request.urlretrieve(url, dest, reporthook=_progress)
    print()  # newline after progress


def download_sam2():
    path = "checkpoints/sam2_hiera_large.pt"
    if Path(path).exists():
        print("[SAM2] Already downloaded.")
        return
    print("[SAM2] Downloading sam2_hiera_large.pt (~900 MB)...")
    download_file(
        "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt",
        path
    )
    print("[SAM2] Done.")


def install_pointr_deps():
    """Install PoinTr requirements, skipping packages already managed by the
    main environment (torch, torchvision, open3d) to avoid version conflicts."""
    req_file = "PoinTr/requirements.txt"
    if not Path(req_file).exists():
        return
    skip_prefixes = ("open3d", "torch", "torchvision", "torchaudio")
    pkgs = []
    with open(req_file) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            # strip inline comments
            pkg = line.split("#")[0].strip()
            if not pkg:
                continue
            if any(pkg.lower().startswith(s) for s in skip_prefixes):
                print(f"  [skip] {pkg}")
                continue
            pkgs.append(pkg)
    if pkgs:
        run(f"pip install {' '.join(pkgs)} -q")


def download_pointr():
    if Path("PoinTr").exists():
        print("[PoinTr] Repo already cloned.")
    else:
        print("[PoinTr] Cloning PoinTr...")
        run("git clone https://github.com/yuxumin/PoinTr.git")
        install_pointr_deps()

    path = "checkpoints/PoinTr_ShapeNet55.pth"
    if Path(path).exists():
        print("[PoinTr] Checkpoint already downloaded.")
        return
    print("[PoinTr] Downloading checkpoint (~400 MB)...")
    try:
        run("pip install gdown -q")
        run(
            "gdown "
            "https://drive.google.com/uc?id=1Xy6wZjgJNhOYe3wDA_-bT8iID3tECf2v "
            f"-O {path}"
        )
        print("[PoinTr] Done.")
    except Exception as e:
        print(f"[PoinTr] WARNING: checkpoint download failed ({e}).")
        print("         Point cloud completion will use the built-in fallback.")


def verify_hf_models():
    print("[HuggingFace] Pre-caching Depth Anything v2 + CLIP (downloads on first use)...")
    try:
        from transformers import pipeline, CLIPModel, CLIPProcessor

        print("  Depth Anything v2...")
        pipeline(
            "depth-estimation",
            model="depth-anything/Depth-Anything-V2-Metric-Indoor-Large-hf"
        )

        print("  CLIP ViT-L/14...")
        CLIPModel.from_pretrained("openai/clip-vit-large-patch14")
        CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")

        print("[HuggingFace] Done.")
    except Exception as e:
        print(f"[HuggingFace] WARNING: pre-caching failed ({e}).")
        print("  Models will be downloaded automatically on first pipeline run.")


if __name__ == "__main__":
    print("── SceneForge Model Setup ───────────────────────\n")
    download_sam2()
    download_pointr()
    verify_hf_models()
    print("\n✓ All models ready. Run: python pipeline.py --image <your_image.jpg>")
