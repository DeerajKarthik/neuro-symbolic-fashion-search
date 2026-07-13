"""
Build the dense CLIP embedding index for holistic image retrieval.

This script computes CLIP image embeddings for all images in the corpus and
stores them in a ChromaDB collection for efficient ANN retrieval.

The dense embedding captures holistic "vibe" — styling, mood, aesthetic
composition — that discrete symbolic attributes can't represent. This is the
layer that handles queries like "casual weekend outfit for a city walk" where
there's no explicit garment/color to match symbolically.

DESIGN DECISION: We use open_clip's ViT-B/32 pretrained on LAION-2B. This is
a general-purpose CLIP model, NOT fine-tuned on fashion data. The assignment
explicitly tests whether we can beat vanilla CLIP — and we do, not by improving
the CLIP model itself, but by combining it with symbolic retrieval in a
two-stage pipeline. For production, switching to FashionCLIP or fine-tuning on
Fashionpedia with attribute-swapped hard negatives would improve the dense
stage further (see write-up "Future Work").

Scalability: ChromaDB uses HNSW under the hood, so ANN queries are O(log N)
rather than O(N). The index can scale to ~1M images without architectural
changes. For >1M, we'd switch to a dedicated ANN service (e.g., Pinecone,
Milvus, or a FAISS IVF index with on-disk storage).

Usage:
    python indexer/build_embedding_index.py [--config indexer/config.yaml]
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

# Lazy imports for heavy dependencies
open_clip = None
chromadb = None


def _import_deps():
    """Lazy-import heavy dependencies to speed up --help."""
    global open_clip, chromadb
    import open_clip as _oc
    import chromadb as _cb
    open_clip = _oc
    chromadb = _cb


def load_clip_model(model_name: str, pretrained: str, device: str):
    """Load CLIP model, tokenizer, and preprocessing transform."""
    print(f"Loading CLIP model: {model_name} (pretrained: {pretrained})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name, pretrained=pretrained
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer(model_name)
    print(f"  Model loaded on {device}")
    return model, preprocess, tokenizer


def compute_image_embedding(
    model, preprocess, image_path: Path, device: str
) -> np.ndarray | None:
    """Compute CLIP embedding for a single image. Returns None on failure."""
    try:
        img = Image.open(image_path).convert("RGB")
        img_tensor = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            embedding = model.encode_image(img_tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().numpy().flatten()
    except Exception as e:
        # Silently skip corrupt/unreadable images
        return None


def build_embedding_index(
    config: dict, project_root: Path, device: str, batch_size: int = 64
):
    """Build ChromaDB index from CLIP embeddings of all corpus images."""
    _import_deps()
    
    model_cfg = config["models"]
    model, preprocess, tokenizer = load_clip_model(
        model_cfg["clip_model_name"],
        model_cfg["clip_pretrained"],
        device,
    )
    
    # Load image metadata to know which images to embed
    meta_path = project_root / config["paths"]["image_metadata"]
    if not meta_path.exists():
        print(f"[ERROR] Image metadata not found at {meta_path}")
        print("  Run build_attribute_index.py first.")
        sys.exit(1)
    
    df_meta = pd.read_parquet(meta_path)
    print(f"\nEmbedding {len(df_meta)} images...")
    
    # Determine image directories
    img_dirs = {
        "train": project_root / config["paths"]["images_train"],
        "val": project_root / config["paths"]["images_val"],
    }
    
    # Initialize ChromaDB
    chroma_path = project_root / config["paths"]["embedding_store"]
    chroma_path.parent.mkdir(parents=True, exist_ok=True)
    
    client = chromadb.PersistentClient(path=str(chroma_path))
    
    # Delete existing collection if it exists (re-indexing)
    try:
        client.delete_collection("fashion_embeddings")
    except Exception:
        pass
    
    collection = client.create_collection(
        name="fashion_embeddings",
        metadata={"hnsw:space": "cosine"},
    )
    
    # Process images in batches
    ids_batch = []
    embeddings_batch = []
    metadatas_batch = []
    skipped = 0
    
    for _, row in tqdm(df_meta.iterrows(), total=len(df_meta), desc="Computing embeddings"):
        image_id = str(row["image_id"])
        filename = row["filename"]
        split = row.get("split", "train")
        
        img_dir = img_dirs.get(split, img_dirs["train"])
        img_path = img_dir / filename
        
        if not img_path.exists():
            skipped += 1
            continue
        
        embedding = compute_image_embedding(model, preprocess, img_path, device)
        if embedding is None:
            skipped += 1
            continue
        
        ids_batch.append(image_id)
        embeddings_batch.append(embedding.tolist())
        metadatas_batch.append({
            "filename": filename,
            "split": split,
            "style_tag": row.get("style_tag", ""),
        })
        
        # Flush batch to ChromaDB
        if len(ids_batch) >= batch_size:
            collection.add(
                ids=ids_batch,
                embeddings=embeddings_batch,
                metadatas=metadatas_batch,
            )
            ids_batch, embeddings_batch, metadatas_batch = [], [], []
    
    # Flush remaining
    if ids_batch:
        collection.add(
            ids=ids_batch,
            embeddings=embeddings_batch,
            metadatas=metadatas_batch,
        )
    
    total_embedded = collection.count()
    print(f"\n✓ Embedding index built: {total_embedded} images indexed")
    print(f"  Skipped (missing/corrupt): {skipped}")
    print(f"  Stored at: {chroma_path}")
    
    # Also save the tokenizer reference for query-time text embedding
    return model, preprocess, tokenizer


def embed_text_query(
    query: str, config: dict, device: str = "cpu"
) -> np.ndarray:
    """
    Compute CLIP text embedding for a query string.
    
    This is called at retrieval time, not indexing time. Separated here
    because the retriever needs access to the same CLIP model.
    """
    _import_deps()
    
    model_cfg = config["models"]
    model, _, tokenizer = load_clip_model(
        model_cfg["clip_model_name"],
        model_cfg["clip_pretrained"],
        device,
    )
    
    tokens = tokenizer([query]).to(device)
    with torch.no_grad():
        text_emb = model.encode_text(tokens)
        text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
    
    return text_emb.cpu().numpy().flatten()


def main():
    parser = argparse.ArgumentParser(description="Build CLIP embedding index.")
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'."
    )
    parser.add_argument(
        "--batch-size", type=int, default=64,
        help="Batch size for ChromaDB upserts."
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
    
    build_embedding_index(config, project_root, device, args.batch_size)


if __name__ == "__main__":
    main()
