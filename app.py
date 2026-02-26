"""
SceneForge — Gradio Demo
Run: python app.py
"""

import os

# Must happen before any HuggingFace / httpx imports.
# Conda on Windows sets SSL_CERT_FILE to a deleted cert bundle, which breaks httpx.
os.environ.pop("SSL_CERT_FILE", None)
os.environ.pop("REQUESTS_CA_BUNDLE", None)

# Redirect HuggingFace cache to the project drive so the system C: drive isn't filled.
from pathlib import Path
_hf_cache = Path(__file__).parent / ".cache" / "huggingface"
_hf_cache.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(_hf_cache))

import gradio as gr
import numpy as np
import cv2
import tempfile


MAX_SIDE = 1024   # cap input image resolution to keep VRAM under control


def _resize_if_needed(image_rgb: np.ndarray) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    if max(h, w) <= MAX_SIDE:
        return image_rgb
    scale = MAX_SIDE / max(h, w)
    new_w, new_h = int(w * scale), int(h * scale)
    return cv2.resize(image_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


# Lazy-load models so they're only loaded once
models = {}

def get_models():
    if "sam" not in models:
        from modules.segmentation import load_sam
        from modules.depth import load_depth_model
        from modules.labelling import load_clip
        from modules.completion import load_pointr

        print("Loading models (first run only)...")
        models["sam"] = load_sam()
        models["depth_pipe"], models["device"] = load_depth_model()
        models["clip"], models["clip_proc"], models["clip_device"] = load_clip(models["device"])
        models["pointr"], _ = load_pointr()
        print("Models ready.")

    return models


def process(image: np.ndarray, run_completion: bool, geo_weight: float):
    m = get_models()

    image_rgb = image[:, :, :3]          # drop alpha if present
    image_rgb = _resize_if_needed(image_rgb)

    # Segment
    from modules.segmentation import segment_image, visualise_segments
    segments = segment_image(image_rgb, m["sam"])
    seg_overlay = visualise_segments(image_rgb, segments)

    # Depth
    from modules.depth import estimate_depth, segments_to_clouds, depth_to_colormap
    depth = estimate_depth(image_rgb, m["depth_pipe"])
    depth_vis = depth_to_colormap(depth)
    depth_vis_rgb = cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB)
    clouds = segments_to_clouds(image_rgb, depth, segments)

    # Label
    from modules.labelling import label_all_segments
    labels = label_all_segments(segments, m["clip"], m["clip_proc"], m["clip_device"])

    # Disambiguate
    from modules.disambiguation import disambiguate_all
    resolved = disambiguate_all(labels, clouds, geo_weight=geo_weight)
    label_map = {r.segment_id: r.label for r in resolved}
    for cloud in clouds:
        cloud.label = label_map.get(cloud.id, "unknown")

    # Completion
    clouds_out = clouds
    if run_completion:
        from modules.completion import complete_clouds
        clouds_out = complete_clouds(clouds, m.get("pointr"), m["device"])

    # Save PLY
    from modules.visualisation import save_cloud, render_plotly_cloud
    tmp = tempfile.mkdtemp()
    ply_path = os.path.join(tmp, "scene_completed.ply")
    save_cloud(clouds_out, ply_path)

    # Interactive 3D figure
    plotly_fig = render_plotly_cloud(clouds_out, labels=label_map)

    # Build label summary
    summary = "**Scene Objects Detected:**\n\n"
    for r in resolved:
        flag = "🔵" if not r.ambiguous else "🟡"
        summary += f"{flag} `#{r.segment_id}` **{r.label}** — conf: {r.confidence:.2f}\n"

    ambiguous_count = sum(1 for r in resolved if r.ambiguous)
    summary += f"\n*{len(resolved)} objects • {ambiguous_count} resolved by geometry*"

    return seg_overlay, depth_vis_rgb, plotly_fig, summary, ply_path


with gr.Blocks(
    title="SceneForge",
    theme=gr.themes.Base(
        primary_hue="violet",
        neutral_hue="slate"
    ),
    css="""
    .gradio-container { max-width: 1300px; margin: auto; }
    h1 { text-align: center; }
    """
) as demo:
    gr.Markdown("""
    # 👁 SceneForge
    ### Semantic + Geometric 3D Scene Reconstruction from a Single Image
    Upload any image. SceneForge will segment it with SAM2, estimate depth with Depth Anything v2,
    label objects with CLIP, resolve ambiguities using geometry, and lift everything to a 3D point cloud.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            img_input = gr.Image(label="Input Image", type="numpy")
            run_completion = gr.Checkbox(label="Run point cloud completion", value=True)
            geo_weight = gr.Slider(0.0, 1.0, value=0.4, step=0.05,
                                   label="Geometric disambiguation weight",
                                   info="0 = CLIP only, 1 = geometry only")
            run_btn = gr.Button("🔍 Reconstruct Scene", variant="primary", size="lg")

        with gr.Column(scale=2):
            with gr.Row():
                seg_out = gr.Image(label="SAM2 Segments")
                depth_out = gr.Image(label="Depth Map")
            viewer_out = gr.Plot(label="3D Point Cloud (rotate / zoom / pan)")
            labels_out = gr.Markdown(label="Detected Objects")
            ply_out = gr.File(label="Download Point Cloud (.ply)")

    run_btn.click(
        process,
        inputs=[img_input, run_completion, geo_weight],
        outputs=[seg_out, depth_out, viewer_out, labels_out, ply_out]
    )

    gr.Examples(
        examples=["data/input/example1.jpg", "data/input/example2.jpg"],
        inputs=img_input,
        label="Example Images"
    )

    gr.Markdown("""
    ---
    **Pipeline:** SAM2 → Depth Anything v2 Metric → CLIP ViT-L/14 → Geometric Disambiguation → PoinTr Completion
    """)


if __name__ == "__main__":
    demo.launch(share=True, show_error=True)
