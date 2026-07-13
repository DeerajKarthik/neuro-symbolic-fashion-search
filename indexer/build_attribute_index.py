"""
Build the symbolic attribute index from Fashionpedia annotations.

This script parses Fashionpedia's COCO-style annotation files and extracts
per-garment-instance structured records into a queryable Parquet file.

Output schema (one row per garment instance):
    image_id:       int    — Fashionpedia image ID
    instance_id:    int    — Annotation ID (unique per garment instance)
    garment_type:   str    — Category name (e.g., "shirt", "pants", "jacket")
    category_id:    int    — Fashionpedia category ID
    color:          str    — Primary color (extracted from attributes)
    attributes:     str    — JSON list of all fine-grained attribute names
    style_attrs:    str    — JSON list of silhouette/style attributes
    bbox:           str    — JSON [x, y, w, h] bounding box
    area:           float  — Segmentation mask area in pixels

Also produces:
    image_metadata.parquet — one row per image with derived style/formality tag
    style_tags.parquet     — per-image style classification

DESIGN DECISION: We use Fashionpedia's ground-truth annotations as the
"detected" garment attributes. This simulates what a production garment-
attribute detector (e.g., a trained mask-RCNN + attribute classifier) would
output, without spending engineering budget on training one. The write-up
must state this clearly and describe the production upgrade path (train an
attribute detector on Fashionpedia's annotations, deploy as a preprocessing
step on new images).

Usage:
    python indexer/build_attribute_index.py [--config indexer/config.yaml]
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
import yaml
from tqdm import tqdm

# Append project root to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexer.color_synonyms import get_canonical_color

# ============================================================================
# Fashionpedia Category Ontology (46 apparel categories)
# ============================================================================
# Source: https://fashionpedia.github.io/home/Fashionpedia_ontology.html
# These are the category IDs and names from the Fashionpedia dataset.
# If the annotation file uses different IDs, we fall back to parsing from the
# annotation file's "categories" field.

FASHIONPEDIA_CATEGORIES = {
    0: "shirt, blouse", 1: "top, t-shirt, sweatshirt", 2: "sweater",
    3: "cardigan", 4: "jacket", 5: "vest", 6: "pants", 7: "shorts",
    8: "skirt", 9: "coat", 10: "dress", 11: "jumpsuit",
    12: "cape", 13: "glasses", 14: "hat", 15: "headband, head covering, hair accessory",
    16: "tie", 17: "glove", 18: "watch", 19: "belt",
    20: "leg warmer", 21: "tights, stockings", 22: "sock",
    23: "shoe", 24: "bag, wallet", 25: "scarf", 26: "umbrella",
    27: "hood", 28: "collar", 29: "lapel", 30: "epaulette",
    31: "sleeve", 32: "pocket", 33: "neckline", 34: "buckle",
    35: "zipper", 36: "applique", 37: "bead", 38: "bow",
    39: "flower", 40: "fringe", 41: "ribbon", 42: "rivet",
    43: "ruffle", 44: "sequin", 45: "tassel",
}

# Categories that are actual garments (vs. parts/accessories/details)
GARMENT_CATEGORY_IDS = set(range(0, 13))  # shirt through cape
ACCESSORY_CATEGORY_IDS = {13, 14, 15, 16, 17, 18, 19, 23, 24, 25, 26}
GARMENT_PART_IDS = set(range(27, 46))  # hood, collar, etc. — garment parts

# ============================================================================
# Fashionpedia Attribute Ontology (294 attributes)
# ============================================================================
# Attributes are encoded as a binary vector in the annotations.
# The attribute names are listed in a specific order in the ontology.
# We load these from the annotation file dynamically.

# Color-related attribute indices (approximate — verified at load time)
# These correspond to attributes like "black," "blue," "red," etc.
COLOR_ATTR_NAMES = {
    "black", "blue", "brown", "cyan", "golden", "gray", "green",
    "orange", "pink", "purple", "red", "silver", "white", "yellow",
}

# Style/silhouette attributes for formality classification
FORMAL_INDICATORS = {
    "shirt, blouse", "tie", "vest", "coat", "dress",
}
FORMAL_ATTR_KEYWORDS = {
    "tailored", "fitted", "structured", "formal", "button",
    "collar", "lapel", "double-breasted", "single-breasted",
}
CASUAL_INDICATORS = {
    "top, t-shirt, sweatshirt", "shorts", "sweater",
}
CASUAL_ATTR_KEYWORDS = {
    "casual", "loose", "relaxed", "oversized", "denim",
    "hoodie", "graphic", "sporty",
}


def load_annotations(ann_path: Path) -> dict:
    """Load a Fashionpedia COCO-style annotation file."""
    print(f"Loading annotations from {ann_path}...")
    with open(ann_path) as f:
        data = json.load(f)
    
    print(f"  Images: {len(data.get('images', []))}")
    print(f"  Annotations: {len(data.get('annotations', []))}")
    print(f"  Categories: {len(data.get('categories', []))}")
    
    # Build category lookup from the annotation file (authoritative source)
    cat_lookup = {}
    for cat in data.get("categories", []):
        cat_lookup[cat["id"]] = cat["name"]
    
    # Build attribute name lookup
    attr_lookup = {}
    for attr in data.get("attributes", []):
        attr_lookup[attr["id"]] = attr["name"]
    
    return data, cat_lookup, attr_lookup


def extract_color_from_attributes(
    attr_ids: list, attr_lookup: dict
) -> str:
    """
    Extract the primary color from a list of attribute IDs.
    
    Fashionpedia attributes include color as one of the attribute types.
    We find the first color-related attribute and return it.
    """
    colors_found = []
    for attr_id in attr_ids:
        attr_name = attr_lookup.get(attr_id, "").lower()
        if attr_name in COLOR_ATTR_NAMES:
            colors_found.append(attr_name)
    
    if colors_found:
        return colors_found[0]  # Primary color
    return ""


def extract_style_attrs(attr_ids: list, attr_lookup: dict) -> list:
    """Extract non-color attributes (silhouette, pattern, fabric, etc.)."""
    style = []
    for attr_id in attr_ids:
        attr_name = attr_lookup.get(attr_id, "").lower()
        if attr_name and attr_name not in COLOR_ATTR_NAMES:
            style.append(attr_name)
    return style


def classify_formality(garment_types: list, all_attrs: list) -> str:
    """
    Derive a coarse style/formality tag per image.
    
    DESIGN DECISION: Rule-based classification from garment types and attributes.
    Simple, interpretable, and sufficient for the assignment. In production, this
    could be a learned classifier trained on fashion-domain labeled data (e.g.,
    FashionStyle14 dataset).
    
    Rules:
        - If formal indicators (tie, blazer, dress shirt) are present → "formal"
        - If casual indicators (t-shirt, hoodie, shorts) dominate → "casual"
        - If outerwear (coat, jacket) is prominent → "outerwear"
        - Default → "casual" (most fashion images)
    """
    garment_set = set(g.lower() for g in garment_types)
    attr_set = set(a.lower() for a in all_attrs)
    
    formal_score = 0
    casual_score = 0
    outerwear_score = 0
    
    # Score based on garment types
    for g in garment_set:
        if g in FORMAL_INDICATORS or any(fi in g for fi in FORMAL_INDICATORS):
            formal_score += 2
        if g in CASUAL_INDICATORS or any(ci in g for ci in CASUAL_INDICATORS):
            casual_score += 2
        if g in {"coat", "jacket"}:
            outerwear_score += 2
    
    # Score based on attributes
    for a in attr_set:
        if any(fk in a for fk in FORMAL_ATTR_KEYWORDS):
            formal_score += 1
        if any(ck in a for ck in CASUAL_ATTR_KEYWORDS):
            casual_score += 1
    
    # Tie is a strong formal signal
    if "tie" in garment_set:
        formal_score += 3
    
    if formal_score > casual_score and formal_score > outerwear_score:
        return "formal"
    elif outerwear_score > casual_score:
        return "outerwear"
    else:
        return "casual"


def build_index(ann_data: dict, cat_lookup: dict, attr_lookup: dict) -> tuple:
    """
    Build the attribute index from annotation data.
    
    Returns:
        instance_records: list of dicts (one per garment instance)
        image_records: list of dicts (one per image with style tag)
    """
    instance_records = []
    image_garments = defaultdict(list)      # image_id -> [garment_type, ...]
    image_all_attrs = defaultdict(list)     # image_id -> [attr, ...]
    image_filenames = {}                    # image_id -> filename
    
    # Build image lookup
    for img in ann_data.get("images", []):
        image_filenames[img["id"]] = img.get("file_name", "")
    
    # Process each annotation (= one garment instance)
    for ann in tqdm(ann_data.get("annotations", []), desc="Processing annotations"):
        image_id = ann["image_id"]
        category_id = ann.get("category_id", -1)
        
        # Skip garment parts (collar, pocket, etc.) — we only index whole garments
        # and accessories, not sub-parts.
        if category_id in GARMENT_PART_IDS:
            continue
        
        garment_type = cat_lookup.get(category_id, f"unknown_{category_id}")
        
        # Parse attributes
        # Fashionpedia stores attributes as a list of attribute IDs
        attr_ids = ann.get("attribute_ids", [])
        
        color = extract_color_from_attributes(attr_ids, attr_lookup)
        style_attrs = extract_style_attrs(attr_ids, attr_lookup)
        all_attr_names = [attr_lookup.get(a, "") for a in attr_ids if a in attr_lookup]
        
        bbox = ann.get("bbox", [])
        area = ann.get("area", 0.0)
        
        record = {
            "image_id": image_id,
            "instance_id": ann.get("id", 0),
            "garment_type": garment_type,
            "category_id": category_id,
            "color": color,
            "attributes": json.dumps(all_attr_names),
            "style_attrs": json.dumps(style_attrs),
            "bbox": json.dumps(bbox),
            "area": float(area) if area else 0.0,
        }
        instance_records.append(record)
        
        # Track per-image aggregates for formality classification
        image_garments[image_id].append(garment_type)
        image_all_attrs[image_id].extend(all_attr_names)
    
    # Build per-image metadata
    image_records = []
    for image_id, filename in image_filenames.items():
        garments = image_garments.get(image_id, [])
        attrs = image_all_attrs.get(image_id, [])
        
        style_tag = classify_formality(garments, attrs)
        
        image_records.append({
            "image_id": image_id,
            "filename": filename,
            "num_garments": len(garments),
            "garment_types": json.dumps(garments),
            "style_tag": style_tag,
        })
    
    return instance_records, image_records


def main():
    parser = argparse.ArgumentParser(description="Build symbolic attribute index.")
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--split", type=str, default="both", choices=["train", "val", "both"],
        help="Which split to index."
    )
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / args.config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    all_instance_records = []
    all_image_records = []

    splits = []
    if args.split in ("train", "both"):
        splits.append(("train", config["paths"]["annotations_train"]))
    if args.split in ("val", "both"):
        splits.append(("val", config["paths"]["annotations_val"]))

    for split_name, ann_rel_path in splits:
        ann_path = project_root / ann_rel_path
        if not ann_path.exists():
            print(f"[WARN] Annotation file not found: {ann_path}")
            print(f"  Run: python data/download_fashionpedia.py --config {args.config}")
            continue

        ann_data, cat_lookup, attr_lookup = load_annotations(ann_path)
        instances, images = build_index(ann_data, cat_lookup, attr_lookup)
        
        # Tag records with split
        for r in instances:
            r["split"] = split_name
        for r in images:
            r["split"] = split_name
        
        all_instance_records.extend(instances)
        all_image_records.extend(images)
        
        print(f"\n  [{split_name}] {len(instances)} garment instances from "
              f"{len(images)} images")

    if not all_instance_records:
        print("\n[ERROR] No records to index. Download data first.")
        sys.exit(1)

    # Restrict the val set to 500 images as requested
    val_images = [img for img in all_image_records if img.get("split") == "val"]
    val_image_ids = set([img["image_id"] for img in val_images[:500]])
    
    filtered_images = []
    filtered_instances = []
    for img in all_image_records:
        if img.get("split") != "val" or img["image_id"] in val_image_ids:
            filtered_images.append(img)
            
    for inst in all_instance_records:
        if inst.get("split") != "val" or inst["image_id"] in val_image_ids:
            filtered_instances.append(inst)
            
    all_image_records = filtered_images
    all_instance_records = filtered_instances
    
    # Inject supplementary metadata (for evaluation diversity and explicit color bindings)
    supp_meta_path = project_root / config["paths"]["supplementary_metadata"]
    if supp_meta_path.exists():
        with open(supp_meta_path) as f:
            supp_data = json.load(f)
        
        for item in supp_data:
            img_id = item["image_id"]
            all_image_records.append({
                "image_id": img_id,
                "filename": item["filename"],
                "num_garments": len(item.get("garments", [])),
                "garment_types": json.dumps([g["garment_type"] for g in item.get("garments", [])]),
                "style_tag": item.get("style_tag", "casual"),
                "split": "supp"
            })
            for idx, g in enumerate(item.get("garments", [])):
                all_instance_records.append({
                    "image_id": img_id,
                    "instance_id": img_id * 100 + idx,
                    "garment_type": g["garment_type"],
                    "category_id": -1,
                    "color": g.get("color", ""),
                    "attributes": json.dumps(g.get("attributes", [])),
                    "style_attrs": json.dumps(g.get("attributes", [])),
                    "bbox": "[]",
                    "area": 0.0,
                    "split": "supp"
                })
        print(f"\n  Added {len(supp_data)} supplementary images to attribute index.")

    # Save to Parquet
    index_dir = (project_root / config["paths"]["attribute_index"]).parent
    index_dir.mkdir(parents=True, exist_ok=True)

    attr_path = project_root / config["paths"]["attribute_index"]
    meta_path = project_root / config["paths"]["image_metadata"]
    style_path = project_root / config["paths"]["style_index"]

    df_instances = pd.DataFrame(all_instance_records)
    df_images = pd.DataFrame(all_image_records)

    df_instances.to_parquet(attr_path, index=False)
    df_images.to_parquet(meta_path, index=False)
    
    # Style tags as separate file for quick joins
    df_style = df_images[["image_id", "style_tag", "split"]].copy()
    df_style.to_parquet(style_path, index=False)

    print(f"\n✓ Attribute index saved to {attr_path}")
    print(f"  {len(df_instances)} garment instances")
    print(f"  {len(df_images)} images")
    print(f"  Style distribution: {dict(df_style['style_tag'].value_counts())}")
    
    # Print some statistics for sanity checking
    print(f"\n  Top garment types:")
    for gt, count in df_instances["garment_type"].value_counts().head(10).items():
        print(f"    {gt}: {count}")
    
    print(f"\n  Top colors:")
    color_counts = df_instances[df_instances["color"] != ""]["color"].value_counts()
    for c, count in color_counts.head(10).items():
        print(f"    {c}: {count}")


if __name__ == "__main__":
    main()
