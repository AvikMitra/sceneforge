# SceneForge

Semantic and geometric 3D scene reconstruction from a single 2D image.

SceneForge takes one photograph and produces a 3D point cloud in which each object is segmented, labelled and completed. No training and no second viewpoint are needed: the pipeline combines 4 pretrained models.

## Pipeline

```
Input image
    |
    |-- SAM2                     per-object segmentation masks
    |-- Depth Anything v2        metric depth for every pixel
    |       '-- back-projection  one 3D point cloud per segment
    |-- CLIP ViT-L/14            label and confidence for each segment
    |-- Geometric disambiguation resolves low-confidence CLIP labels
    '-- Point-E                  completes the hidden geometry of each object
            '-- labelled 3D scene
```

When CLIP gives low confidence between 2 labels for a segment, the disambiguation step chooses between them using the segment's geometry: its height in the scene, its planarity, its depth variance and its size relative to the other segments. This step needs no extra training. Where Point-E is not installed, a simpler fallback completer is used.

## Setup

Python 3.10 or later is required. A CUDA GPU is recommended; the pipeline runs on a CPU, but slowly.

```bash
git clone https://github.com/AvikMitra/sceneforge
cd sceneforge

pip install torch torchvision transformers open3d opencv-python numpy matplotlib Pillow scipy tqdm gradio huggingface-hub timm einops

# SAM2, installed from source
git clone https://github.com/facebookresearch/segment-anything-2.git
pip install -e segment-anything-2/

# Point-E, installed from source
git clone https://github.com/openai/point-e.git
pip install -e point-e/

# Downloads the SAM2 checkpoint (about 900 MB) and caches Depth Anything v2 and CLIP
python setup_models.py
```

## Usage

Run the pipeline on one image:

```bash
python pipeline.py --image data/input/scene.jpg --interactive
```

Start the Gradio demo, which opens at http://localhost:7860:

```bash
python app.py
```

Evaluate the labelling on a set of test images:

```bash
python evaluate.py --input data/test/ --labels data/test/labels.json
```

## Outputs

| File | Contents |
|---|---|
| `*_segments.jpg` | SAM2 segmentation overlay |
| `*_depth.jpg` | Depth map |
| `*_result.png` | Figure comparing the stages of the pipeline |
| `*_partial.ply` | Point cloud lifted from the depth map |
| `*_completed.ply` | Point cloud after completion |

The `.ply` files open in [MeshLab](https://www.meshlab.net/) or [CloudCompare](https://www.cloudcompare.org/).

## Models

| Model | Role | Source |
|---|---|---|
| SAM2 Hiera-L | Segmentation | Meta AI |
| Depth Anything v2 (metric) | Depth estimation | Hugging Face |
| CLIP ViT-L/14 | Semantic labelling | OpenAI |
| Point-E | Point cloud completion | OpenAI |

## Project structure

```
sceneforge/
  modules/
    segmentation.py     SAM2 wrapper
    depth.py            Depth Anything v2 and point cloud lifting
    labelling.py        CLIP labelling
    disambiguation.py   geometric disambiguation of uncertain labels
    completion.py       Point-E completion, with a fallback
    visualisation.py    Open3D and matplotlib rendering
  pipeline.py           command-line entry point
  app.py                Gradio demo
  evaluate.py           evaluation and metrics
  setup_models.py       model downloads
```

## Contributors

Avik Mitra and Jeffrin.
