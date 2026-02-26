"""
Module 3: Semantic Labelling
Uses CLIP to label each segment with a semantic class and confidence.
Low-confidence predictions get flagged for geometric disambiguation.
"""

import numpy as np
import torch
from PIL import Image
from dataclasses import dataclass
from typing import List
from modules.segmentation import Segment


CANDIDATE_LABELS = [
    "chair", "table", "desk", "sofa", "couch", "bed", "cabinet", "shelf",
    "lamp", "monitor", "keyboard", "mouse", "book", "bottle", "cup", "mug",
    "plant", "vase", "picture frame", "window", "door", "wall", "floor", "ceiling",
    "person", "backpack", "bag", "phone", "laptop", "TV", "box", "pillow",
    "car", "bicycle", "tree", "building", "sky", "road", "sidewalk"
]

AMBIGUITY_THRESHOLD = 0.25   # below this → geometry will help resolve


@dataclass
class LabelResult:
    segment_id: int
    label: str
    confidence: float
    top3: list          # [(label, score), ...]
    ambiguous: bool


def load_clip(device=None):
    from transformers import CLIPProcessor, CLIPModel
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-large-patch14").to(device)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14")
    return model, processor, device


def label_segment(
    crop: np.ndarray,
    model,
    processor,
    device: str,
    candidates: List[str] = None
) -> tuple[str, float, list]:
    candidates = candidates or CANDIDATE_LABELS
    pil = Image.fromarray(crop)

    inputs = processor(
        text=[f"a photo of a {c}" for c in candidates],
        images=pil,
        return_tensors="pt",
        padding=True
    ).to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits_per_image[0]
        probs = logits.softmax(dim=0).cpu().numpy()

    top_idx = np.argsort(probs)[::-1][:3]
    top3 = [(candidates[i], float(probs[i])) for i in top_idx]

    return top3[0][0], float(top3[0][1]), top3


def label_all_segments(
    segments: List[Segment],
    model, processor, device,
    candidates: List[str] = None
) -> List[LabelResult]:
    results = []
    for seg in segments:
        label, conf, top3 = label_segment(seg.crop, model, processor, device, candidates)
        results.append(LabelResult(
            segment_id=seg.id,
            label=label,
            confidence=conf,
            top3=top3,
            ambiguous=conf < AMBIGUITY_THRESHOLD
        ))
    return results
