#!/usr/bin/env python3
"""
Download and prepare Fashionpedia dataset.

Fashionpedia (https://fashionpedia.github.io/home/) is a large-scale fashion
dataset with instance segmentation and fine-grained attribute annotations.
It provides ~48K images with ~342K garment instances annotated with:
  - 46 apparel categories (shirt, pants, jacket, etc.)
  - 294 fine-grained attributes (color, pattern, silhouette, fabric, etc.)
  - Instance-level segmentation masks and bounding boxes

Annotation format follows COCO-style JSON with extended attribute fields.

Usage:
    python data/download_fashionpedia.py --config indexer/config.yaml

This script downloads annotations and provides instructions for image download.
Images must be downloaded separately from the COCO dataset (Fashionpedia uses
COCO 2017 images as its base).

References:
    - Paper: https://arxiv.org/abs/2004.12276
    - GitHub: https://github.com/cvdfoundation/fashionpedia
    - Annotations: https://s3.amazonaws.com/ifashionist-dataset/annotations/
"""

import argparse
import json
import os
import sys
from pathlib import Path

import requests
import yaml
from tqdm import tqdm


# Fashionpedia annotation URLs (hosted on AWS S3 by the dataset authors)
ANNOTATION_URLS = {
    "instances_attributes_train2020.json": (
        "https://s3.amazonaws.com/ifashionist-dataset/annotations/"
        "instances_attributes_train2020.json"
    ),
    "instances_attributes_val2020.json": (
        "https://s3.amazonaws.com/ifashionist-dataset/annotations/"
        "instances_attributes_val2020.json"
    ),
}

# COCO 2017 image URLs (Fashionpedia uses a subset of COCO images)
COCO_IMAGE_URLS = {
    "train": "http://images.cocodataset.org/zips/train2017.zip",
    "val": "http://images.cocodataset.org/zips/val2017.zip",
}


def download_file(url: str, dest_path: Path, desc: str = "") -> bool:
    """Download a file with progress bar. Returns True on success."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists():
        print(f"  [SKIP] {dest_path} already exists.")
        return True

    print(f"  Downloading {desc or url}...")
    try:
        resp = requests.get(url, stream=True, timeout=60)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=dest_path.name
        ) as pbar:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
                pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"  [ERROR] Failed to download {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def download_annotations(data_root: Path) -> bool:
    """Download Fashionpedia annotation JSON files."""
    print("\n=== Downloading Fashionpedia Annotations ===")
    all_ok = True
    for filename, url in ANNOTATION_URLS.items():
        dest = data_root / filename
        if not download_file(url, dest, desc=filename):
            all_ok = False
    return all_ok


def print_image_instructions():
    """Print manual instructions for downloading COCO images."""
    print("\n" + "=" * 72)
    print("IMAGE DOWNLOAD INSTRUCTIONS")
    print("=" * 72)
    print("""
Fashionpedia uses images from COCO 2017. Due to their size (~18GB train,
~1GB val), we don't auto-download them. Choose one of these options:

OPTION 1 — Full COCO download (recommended for completeness):
  wget http://images.cocodataset.org/zips/train2017.zip
  wget http://images.cocodataset.org/zips/val2017.zip
  unzip train2017.zip -d data/raw/fashionpedia/train/
  unzip val2017.zip -d data/raw/fashionpedia/val/

OPTION 2 — Download only Fashionpedia-relevant images (faster):
  After annotations are downloaded, run:
    python data/download_fashionpedia.py --images-only --config indexer/config.yaml
  This downloads only the ~48K images referenced in the annotations.

OPTION 3 — Work with a subset for development:
  python data/download_fashionpedia.py --subset 500 --config indexer/config.yaml
  Downloads first N images for rapid prototyping.
""")
    print("=" * 72)


def download_referenced_images(
    data_root: Path, annotations_path: Path, image_dir: Path,
    subset: int | None = None
) -> int:
    """Download only images referenced in the Fashionpedia annotations."""
    print(f"\n=== Downloading images referenced in {annotations_path.name} ===")
    
    with open(annotations_path) as f:
        ann_data = json.load(f)

    images = ann_data.get("images", [])
    if subset:
        images = images[:subset]
        print(f"  (Subset mode: downloading first {subset} images)")

    image_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0

    for img_info in tqdm(images, desc="Downloading images"):
        # Fashionpedia images follow COCO naming: COCO_train2017_XXXXXXXXXXXX.jpg
        # or have a coco_url / flickr_url field
        filename = img_info.get("file_name", "")
        coco_url = img_info.get("coco_url", "")
        original_url = img_info.get("original_url", "")
        download_url = coco_url or original_url
        
        dest = image_dir / filename
        if dest.exists():
            downloaded += 1
            continue

        if download_url:
            try:
                resp = requests.get(download_url, timeout=30)
                resp.raise_for_status()
                dest.parent.mkdir(parents=True, exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(resp.content)
                downloaded += 1
            except Exception:
                pass  # Skip failed downloads silently in batch mode

    print(f"  Downloaded {downloaded}/{len(images)} images to {image_dir}")
    return downloaded


def create_supplementary_dir(data_root: Path):
    """Create the supplementary images directory with a README."""
    supp_dir = data_root.parent / "supplementary" / "images"
    supp_dir.mkdir(parents=True, exist_ok=True)
    
    readme = supp_dir.parent / "README.md"
    if not readme.exists():
        readme.write_text("""# Supplementary Environment-Diverse Images

## Purpose
Fashionpedia images are predominantly studio/e-commerce shots with plain
backgrounds. To satisfy the assignment's requirement for environment diversity
(office / street / park / home), we supplement the corpus with a small set
of images (~100-200) that have clear, diverse backgrounds.

## Sources (choose one or more)
1. **Unsplash** — search for "person in office," "person walking city street,"
   "person in park," "person at home." Download under Unsplash license.
2. **DeepFashion2** — filter for images with complex backgrounds.
3. **Manual curation** — any permissively-licensed fashion photos with
   clear environmental context.

## Metadata format
Each supplementary image should have an entry in `metadata.json`:
```json
[
    {
        "image_id": "supp_001",
        "filename": "office_person_01.jpg",
        "source": "unsplash",
        "scene_label": "office",
        "garments": [
            {"type": "blazer", "color": "navy", "attributes": ["formal", "fitted"]}
        ],
        "notes": "Person in business suit at desk with monitor visible"
    }
]
```

## DESIGN DECISION (document in write-up)
This augmentation is an intentional scope decision: Fashionpedia alone cannot
demonstrate environment-aware retrieval because most images lack real backgrounds.
In production, the corpus would naturally include street-style, lifestyle, and
contextual fashion photography. This small supplement simulates that diversity
for evaluation purposes.
""")
    
    # Create an empty metadata.json template
    metadata_path = supp_dir.parent / "metadata.json"
    if not metadata_path.exists():
        metadata_path.write_text("[]")
    
    print(f"\n  Created supplementary directory at {supp_dir}")
    print(f"  See {readme} for instructions on adding environment-diverse images.")


def main():
    parser = argparse.ArgumentParser(
        description="Download and prepare Fashionpedia dataset."
    )
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--images-only", action="store_true",
        help="Only download images (assumes annotations already exist)."
    )
    parser.add_argument(
        "--subset", type=int, default=1000,
        help="Download only first N images for rapid prototyping."
    )
    parser.add_argument(
        "--skip-images", action="store_true",
        help="Skip image download, only download annotations."
    )
    args = parser.parse_args()

    # Load config
    project_root = Path(__file__).resolve().parent.parent
    config_path = project_root / args.config
    with open(config_path) as f:
        config = yaml.safe_load(f)

    data_root = project_root / config["paths"]["fashionpedia_root"]
    data_root.mkdir(parents=True, exist_ok=True)

    if not args.images_only:
        # Step 1: Download annotations
        download_annotations(data_root)
        
        # Step 2: Create supplementary directory
        create_supplementary_dir(data_root)

    # Step 3: Download images (if requested)
    if not args.skip_images:
        ann_train = project_root / config["paths"]["annotations_train"]
        img_train = project_root / config["paths"]["images_train"]
        
        if ann_train.exists():
            download_referenced_images(
                data_root, ann_train, img_train, subset=args.subset
            )
        else:
            print(f"\n  [WARN] Annotations not found at {ann_train}")
            print("  Run without --images-only first to download annotations.")

        ann_val = project_root / config["paths"]["annotations_val"]
        img_val = project_root / config["paths"]["images_val"]
        
        if ann_val.exists():
            download_referenced_images(
                data_root, ann_val, img_val, subset=args.subset
            )
    else:
        print_image_instructions()

    print("\n✓ Fashionpedia preparation complete.")
    print("  Next steps:")
    print("    1. Ensure images are downloaded (see instructions above)")
    print("    2. Run: python indexer/build_attribute_index.py")
    print("    3. Run: python indexer/build_embedding_index.py")
    print("    4. Run: python indexer/build_scene_index.py")
    print("    5. Run: python eval/run_eval_queries.py")


if __name__ == "__main__":
    main()
