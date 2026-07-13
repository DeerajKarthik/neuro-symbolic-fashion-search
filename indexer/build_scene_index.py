"""
Build scene/environment pseudo-labels for each image using CLIP zero-shot.

Fashionpedia has NO location/environment labels. This script pseudo-labels each
image's scene (office / urban street / park / home / studio / runway / beach /
other) using CLIP zero-shot classification against engineered prompts.

DESIGN DECISION: This is explicitly noisy. Most Fashionpedia images are studio/
e-commerce shots with plain or minimal backgrounds. We address this in two ways:

1. BACKGROUND ENTROPY FILTER: We estimate the "background complexity" of each
   image using pixel-level entropy in the border regions. Images with very low
   entropy (plain white/gray backgrounds) are assigned scene_label="studio"
   regardless of CLIP's prediction, since CLIP often hallucinates scenes for
   studio shots.

2. SUPPLEMENTARY IMAGES: The system supports adding environment-diverse images
   (see data/supplementary/) to improve coverage of office/street/park/home
   scenarios. See the write-up for justification of this data augmentation.

In production, this would be replaced by a dedicated scene classifier trained on
Places365 or a similar dataset, or by fine-tuned CLIP with scene-specific
contrastive training.

Usage:
    python indexer/build_scene_index.py [--config indexer/config.yaml]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Lazy imports
open_clip = None


def _import_deps():
    global open_clip
    import open_clip as _oc
    open_clip = _oc


def compute_background_entropy(image: Image.Image, border_fraction: float = 0.15) -> float:
    """
    Estimate background complexity using pixel entropy in border regions.
    
    The intuition: studio shots have uniform borders (low entropy), while
    outdoor/indoor scenes have varied backgrounds (high entropy).
    
    Args:
        image: PIL Image
        border_fraction: fraction of image width/height to use as border
    
    Returns:
        Entropy value (higher = more complex background)
    """
    img_array = np.array(image.convert("L"))  # Grayscale
    h, w = img_array.shape
    
    border_h = max(1, int(h * border_fraction))
    border_w = max(1, int(w * border_fraction))
    
    # Extract border pixels (top, bottom, left, right strips)
    border_pixels = np.concatenate([
        img_array[:border_h, :].flatten(),       # Top
        img_array[-border_h:, :].flatten(),      # Bottom
        img_array[border_h:-border_h, :border_w].flatten(),   # Left
        img_array[border_h:-border_h, -border_w:].flatten(),  # Right
    ])
    
    # Compute histogram-based entropy
    hist, _ = np.histogram(border_pixels, bins=256, range=(0, 256), density=True)
    hist = hist[hist > 0]  # Remove zero bins
    entropy = -np.sum(hist * np.log2(hist))
    
    return float(entropy)


def classify_scene_clip(
    model, preprocess, tokenizer, image: Image.Image,
    scene_prompts: list, device: str
) -> tuple:
    """
    Zero-shot scene classification using CLIP.
    
    Returns:
        (predicted_scene: str, confidence: float, all_scores: dict)
    """
    # Encode image
    img_tensor = preprocess(image).unsqueeze(0).to(device)
    
    # Encode scene prompts
    text_tokens = tokenizer(scene_prompts).to(device)
    
    with torch.no_grad():
        image_features = model.encode_image(img_tensor)
        text_features = model.encode_text(text_tokens)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        # Cosine similarity
        similarities = (image_features @ text_features.T).squeeze(0)
        probs = similarities.softmax(dim=-1)
    
    probs_np = probs.cpu().numpy()
    best_idx = int(np.argmax(probs_np))
    
    return best_idx, float(probs_np[best_idx]), {
        i: float(p) for i, p in enumerate(probs_np)
    }


def build_scene_index(
    config: dict, project_root: Path, device: str
):
    """Build scene pseudo-labels for all corpus images."""
    _import_deps()
    
    scene_cfg = config["scene_labeling"]
    model_cfg = config["models"]
    
    # Load CLIP model
    print(f"Loading CLIP model for scene classification...")
    model, preprocess, _ = open_clip.create_model_and_transforms(
        model_cfg["clip_model_name"],
        pretrained=model_cfg["clip_pretrained"],
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_cfg["clip_model_name"])
    
    # Build scene prompts from config
    categories = scene_cfg["categories"]
    prompt_template = scene_cfg["prompt_template"]
    scene_descriptions = scene_cfg["scene_descriptions"]
    
    scene_prompts = []
    for cat in categories:
        desc = scene_descriptions.get(cat, cat.replace("_", " "))
        prompt = prompt_template.format(scene_description=desc)
        scene_prompts.append(prompt)
    
    print(f"  Scene categories: {categories}")
    print(f"  Prompts: {scene_prompts[:3]}... ({len(scene_prompts)} total)")
    
    min_entropy = scene_cfg.get("min_bg_entropy", 3.5)
    
    # Load image metadata
    meta_path = project_root / config["paths"]["image_metadata"]
    if not meta_path.exists():
        print(f"[ERROR] Image metadata not found at {meta_path}")
        sys.exit(1)
    
    df_meta = pd.read_parquet(meta_path)
    img_dirs = {
        "train": project_root / config["paths"]["images_train"],
        "val": project_root / config["paths"]["images_val"],
    }
    
    scene_records = []
    skipped = 0
    entropy_overrides = 0
    
    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Scene labeling"):
        image_id = row["image_id"]
        filename = row["filename"]
        split = row.get("split", "train")
        
        img_dir = img_dirs.get(split, img_dirs["train"])
        img_path = img_dir / filename
        
        if not img_path.exists():
            skipped += 1
            continue
        
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception:
            skipped += 1
            continue
        
        # Step 1: Check background entropy
        entropy = compute_background_entropy(img)
        
        # Step 2: CLIP zero-shot classification
        best_idx, confidence, all_scores = classify_scene_clip(
            model, preprocess, tokenizer, img, scene_prompts, device
        )
        
        predicted_scene = categories[best_idx]
        
        # Step 3: Override low-entropy images to "studio"
        # DESIGN DECISION: If background is very uniform (low entropy), CLIP's
        # scene prediction is unreliable — it often hallucinates scenes for
        # studio shots. We override to "studio" with a note.
        entropy_override = False
        if entropy < min_entropy:
            predicted_scene = "studio"
            entropy_override = True
            entropy_overrides += 1
        
        scene_records.append({
            "image_id": image_id,
            "scene_label": predicted_scene,
            "scene_confidence": round(confidence, 4),
            "bg_entropy": round(entropy, 4),
            "entropy_override": entropy_override,
            "clip_raw_prediction": categories[best_idx],
            "all_scores": json.dumps({
                categories[i]: round(s, 4) for i, s in all_scores.items()
            }),
        })
    
    # Process supplementary images if they exist
    supp_meta_path = project_root / config["paths"]["supplementary_metadata"]
    if supp_meta_path.exists():
        with open(supp_meta_path) as f:
            supp_data = json.load(f)
        
        supp_img_dir = project_root / config["paths"]["supplementary_images"]
        
        for item in supp_data:
            scene_records.append({
                "image_id": item["image_id"],
                "scene_label": item.get("scene_label", "other"),
                "scene_confidence": 1.0,  # Ground-truth label
                "bg_entropy": 99.0,       # Placeholder
                "entropy_override": False,
                "clip_raw_prediction": item.get("scene_label", "other"),
                "all_scores": json.dumps({}),
            })
        
        print(f"\n  Added {len(supp_data)} supplementary images with ground-truth scene labels")
    
    # Save to Parquet
    df_scenes = pd.DataFrame(scene_records)
    scene_path = project_root / config["paths"]["scene_index"]
    scene_path.parent.mkdir(parents=True, exist_ok=True)
    df_scenes.to_parquet(scene_path, index=False)
    
    print(f"\n✓ Scene index built: {len(df_scenes)} images labeled")
    print(f"  Skipped (missing/corrupt): {skipped}")
    print(f"  Entropy overrides to 'studio': {entropy_overrides}")
    print(f"  Scene distribution:")
    for scene, count in df_scenes["scene_label"].value_counts().items():
        print(f"    {scene}: {count}")
    print(f"  Saved to: {scene_path}")


def main():
    parser = argparse.ArgumentParser(description="Build scene pseudo-label index.")
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / args.config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print(f"Using device: {device}")
    build_scene_index(config, project_root, device)


if __name__ == "__main__":
    main()
