# SceneForge

**Semantic and Geometric 3D Scene Reconstruction from a Single 2D Frame**

Single image in → labelled, completed 3D point cloud out.

No training. No multi-view setup. Just one photo and four foundational models working together.

---

## Pipeline

```
Input Image
    │
    ├─► SAM2                  → Per-object segmentation masks
    ├─► Depth Anything v2     → Metric per-pixel depth map
    │       └──────────────── → Back-project to 3D point cloud (one cloud per segment)
    ├─► CLIP ViT-L/14         → Semantic label + confidence per segment
    ├─► Geometric Disambig.   → Resolves low-confidence CLIP labels using spatial priors
    └─► PoinTr                → Completes occluded geometry per object
            └──────────────── → Final labelled 3D scene
```

**The novel contribution:** When CLIP is uncertain between two labels, geometric features (height in scene, planarity, depth variance, relative size) act as a prior to resolve the ambiguity — no extra training required.

---

## Setup

```bash
git clone https://github.com/your-username/sceneforge
cd sceneforge

# Core
pip install torch torchvision transformers open3d opencv-python numpy matplotlib Pillow scipy tqdm gradio huggingface-hub timm einops

# SAM2 from source
git clone https://github.com/facebookresearch/segment-anything-2.git
pip install -e segment-anything-2/

mkdir -p checkpoints
curl -L -o checkpoints/sam2_hiera_large.pt \
  https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt


git clone https://github.com/openai/point-e.git
cd point-e
pip install -e .
```

Requires: Python 3.10+, CUDA GPU recommended (runs on CPU but slowly).

---

## Usage

**Single image:**
```bash
python pipeline.py --image data/input/scene.jpg --interactive
```

**Gradio demo:**
```bash
python app.py
# Opens at http://localhost:7860 with a public share link
```

**Evaluate on a test set:**
```bash
python evaluate.py --input data/test/ --labels data/test/labels.json
```

---

## Outputs

| File | Description |
|---|---|
| `*_segments.jpg` | SAM2 segmentation overlay |
| `*_depth.jpg` | Depth map (Plasma colormap) |
| `*_result.png` | Full pipeline comparison figure |
| `*_partial.ply` | Raw lifted point cloud |
| `*_completed.ply` | Geometry-completed point cloud |

Open `.ply` files in [MeshLab](https://www.meshlab.net/) or [CloudCompare](https://www.cloudcompare.org/).

---

## Results

| Method | Labelling Accuracy | Ambiguous Segments Resolved |
|---|---|---|
| CLIP only | baseline | — |
| CLIP + Geometric Prior (ours) | +X.X% | XX% |

*Numbers from evaluation on XX test scenes. Run `evaluate.py` to reproduce.*

---

## Stack

| Model | Role | Source |
|---|---|---|
| SAM2 Hiera-L | Segmentation | Meta AI |
| Depth Anything v2 Metric | Depth estimation | HuggingFace |
| CLIP ViT-L/14 | Semantic labelling | OpenAI |
| PoinTr | Point cloud completion | NeurIPS 2021 |

---

## Project Structure

```
sceneforge/
  modules/
    segmentation.py     # SAM2 wrapper
    depth.py            # Depth Anything + point cloud lifting
    labelling.py        # CLIP semantic labelling
    disambiguation.py   # Geometric prior disambiguation (novel)
    completion.py       # PoinTr / fallback completion
    visualisation.py    # Open3D + matplotlib rendering
  pipeline.py           # CLI orchestrator
  app.py                # Gradio demo
  evaluate.py           # Evaluation + metrics
  setup_models.py       # Model download script
```
