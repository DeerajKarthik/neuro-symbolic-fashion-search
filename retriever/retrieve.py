"""
Two-stage neuro-symbolic retriever: symbolic candidate generation → dense re-rank.

This is the core retrieval pipeline. It combines:
    1. Symbolic attribute matching (high recall, solves compositionality)
    2. Dense CLIP re-ranking (high precision, captures vibe/style)
    3. Scene matching (environment awareness)

The key insight: CLIP's compositional failure is a *binding* problem — one
pooled embedding can't track which color belongs to which garment. By using
Fashionpedia's per-instance annotations as a symbolic index, we solve binding
at the data level and reserve CLIP for what it's good at: holistic style matching.

Usage:
    # As a module
    from retriever.retrieve import Retriever
    r = Retriever(config_path="indexer/config.yaml")
    results = r.retrieve("A red tie and a white shirt in a formal setting", k=5)
    
    # As CLI
    python retriever/retrieve.py --query "casual weekend outfit" --k 10
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retriever.query_parser import parse_query
from retriever.scoring import (
    compute_attribute_match_score,
    compute_final_score,
    compute_scene_match_score,
    compute_style_match_score,
)

# Lazy imports for heavy deps
open_clip = None
chromadb = None


def _import_deps():
    global open_clip, chromadb
    import open_clip as _oc
    import chromadb as _cb
    open_clip = _oc
    chromadb = _cb


class Retriever:
    """
    Two-stage neuro-symbolic fashion image retriever.
    
    Architecture:
        Stage 1 (Symbolic — recall-oriented):
            Filter candidates from the attribute index where garment_type + color
            match query slots. For compositional queries (multiple garments),
            requires PER-INSTANCE matches in the SAME image.
        
        Stage 2 (Dense — precision-oriented):
            Re-rank Stage 1 candidates using:
                - CLIP text-image cosine similarity
                - Attribute match fraction (from Stage 1)
                - Scene match score
            Combined via weighted sum: α*clip + β*attr + γ*scene
    
    Scalability: The symbolic stage filters the corpus to a bounded candidate
    set (default 200), so the dense stage never runs a full corpus scan. The
    attribute index is a Parquet file queried via pandas (can be swapped for
    DuckDB or SQLite for larger corpora without API changes). The embedding
    index uses ChromaDB's HNSW for O(log N) ANN search.
    """
    
    def __init__(self, config_path: str = "indexer/config.yaml", device: str = "auto"):
        _import_deps()
        
        self.project_root = Path(__file__).resolve().parent.parent
        config_path = self.project_root / config_path
        
        with open(config_path) as f:
            self.config = yaml.safe_load(f)
        
        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        # Load indexes (lazy — only when first query arrives)
        self._attr_index = None
        self._image_meta = None
        self._scene_index = None
        self._style_index = None
        self._chroma_collection = None
        self._clip_model = None
        self._clip_preprocess = None
        self._clip_tokenizer = None
    
    def _ensure_indexes_loaded(self):
        """Lazy-load all indexes on first query."""
        if self._attr_index is not None:
            return
        
        print("Loading indexes...")
        
        # Attribute index
        attr_path = self.project_root / self.config["paths"]["attribute_index"]
        if attr_path.exists():
            self._attr_index = pd.read_parquet(attr_path)
            print(f"  Attribute index: {len(self._attr_index)} instances")
        else:
            print(f"  [WARN] Attribute index not found at {attr_path}")
            self._attr_index = pd.DataFrame()
        
        # Image metadata
        meta_path = self.project_root / self.config["paths"]["image_metadata"]
        if meta_path.exists():
            self._image_meta = pd.read_parquet(meta_path)
            print(f"  Image metadata: {len(self._image_meta)} images")
        else:
            self._image_meta = pd.DataFrame()
        
        # Scene index
        scene_path = self.project_root / self.config["paths"]["scene_index"]
        if scene_path.exists():
            self._scene_index = pd.read_parquet(scene_path)
            print(f"  Scene index: {len(self._scene_index)} images")
        else:
            self._scene_index = pd.DataFrame()
        
        # Style index
        style_path = self.project_root / self.config["paths"]["style_index"]
        if style_path.exists():
            self._style_index = pd.read_parquet(style_path)
            print(f"  Style index: {len(self._style_index)} images")
        else:
            self._style_index = pd.DataFrame()
        
        # ChromaDB embedding index
        chroma_path = self.project_root / self.config["paths"]["embedding_store"]
        if chroma_path.exists():
            client = chromadb.PersistentClient(path=str(chroma_path))
            try:
                self._chroma_collection = client.get_collection("fashion_embeddings")
                print(f"  Embedding index: {self._chroma_collection.count()} images")
            except Exception as e:
                print(f"  [WARN] Could not load embedding collection: {e}")
        else:
            print(f"  [WARN] Embedding store not found at {chroma_path}")
        
        # CLIP model for query embedding
        model_cfg = self.config["models"]
        print(f"  Loading CLIP model ({model_cfg['clip_model_name']})...")
        model, preprocess, _ = open_clip.create_model_and_transforms(
            model_cfg["clip_model_name"],
            pretrained=model_cfg["clip_pretrained"],
        )
        self._clip_model = model.to(self.device).eval()
        self._clip_preprocess = preprocess
        self._clip_tokenizer = open_clip.get_tokenizer(model_cfg["clip_model_name"])
        print("  Indexes loaded.\n")
    
    def _embed_text(self, text: str) -> np.ndarray:
        """Compute CLIP text embedding for a query."""
        tokens = self._clip_tokenizer([text]).to(self.device)
        with torch.no_grad():
            text_emb = self._clip_model.encode_text(tokens)
            text_emb = text_emb / text_emb.norm(dim=-1, keepdim=True)
        return text_emb.cpu().numpy().flatten()
    
    def retrieve(
        self,
        query: str,
        k: int = 10,
        alpha: float | None = None,
        beta: float | None = None,
        gamma: float | None = None,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k images for a natural language query.
        
        Args:
            query: Natural language fashion description
            k: Number of results to return
            alpha: CLIP similarity weight (default from config)
            beta: Attribute match weight (default from config)
            gamma: Scene match weight (default from config)
            verbose: Print progress and score breakdowns
        
        Returns:
            List of result dicts, each containing:
                image_id, filename, score, breakdown, parsed_query
        """
        self._ensure_indexes_loaded()
        
        # Load scoring weights from config (allow override)
        ret_cfg = self.config["retrieval"]
        alpha = alpha if alpha is not None else ret_cfg["alpha"]
        beta = beta if beta is not None else ret_cfg["beta"]
        gamma = gamma if gamma is not None else ret_cfg["gamma"]
        stage1_max = ret_cfg["stage1_max_candidates"]
        
        # Step 1: Parse query
        parsed = parse_query(query)
        if verbose:
            print(f"Query: {query}")
            print(f"Parsed: {json.dumps(parsed, indent=2, default=str)}")
        
        # Step 2: Stage 1 — Symbolic candidate generation
        candidates = self._stage1_symbolic(parsed, stage1_max, verbose)
        
        # Step 3: Stage 2 — Dense re-ranking
        results = self._stage2_dense_rerank(
            parsed, candidates, k, alpha, beta, gamma, verbose
        )
        
        return results
    
    def _stage1_symbolic(
        self,
        parsed: Dict[str, Any],
        max_candidates: int,
        verbose: bool,
    ) -> List[int]:
        """
        Stage 1: Symbolic candidate generation from attribute index.
        
        If the query specifies garments, filter for images that contain
        per-instance matches. If no garments specified (vibe-only query),
        skip this stage and pass all images to Stage 2.
        
        Returns: list of candidate image_ids
        """
        query_garments = parsed.get("garments", [])
        query_scene = parsed.get("scene")
        query_style = parsed.get("style_descriptor")
        
        # If no specific garments, skip symbolic filtering
        # (rely on CLIP + scene match in Stage 2)
        if not query_garments or all(not g.get("type") for g in query_garments):
            if verbose:
                print(f"\n[Stage 1] No garments specified → passing all images")
            all_ids = self._image_meta["image_id"].tolist() if len(self._image_meta) > 0 else []
            return all_ids[:max_candidates]
        
        if len(self._attr_index) == 0:
            if verbose:
                print(f"\n[Stage 1] Attribute index empty → passing all images")
            return self._image_meta["image_id"].tolist()[:max_candidates]
        
        # Score each image by per-instance attribute matching
        # Group attribute index by image_id for efficient lookup
        grouped = self._attr_index.groupby("image_id")
        
        scored_images = []
        
        for image_id, group in grouped:
            instances = group.to_dict("records")
            match_score, details = compute_attribute_match_score(
                query_garments, instances
            )
            
            if match_score > 0:
                # Boost score if scene or style also match
                scene_boost = 0.0
                if query_scene and len(self._scene_index) > 0:
                    scene_row = self._scene_index[
                        self._scene_index["image_id"] == image_id
                    ]
                    if len(scene_row) > 0:
                        scene_label = scene_row.iloc[0]["scene_label"]
                        scene_score, _ = compute_scene_match_score(
                            query_scene, scene_label
                        )
                        scene_boost = 0.1 * scene_score
                
                style_boost = 0.0
                if query_style and len(self._style_index) > 0:
                    style_row = self._style_index[
                        self._style_index["image_id"] == image_id
                    ]
                    if len(style_row) > 0:
                        image_style = style_row.iloc[0]["style_tag"]
                        style_score, _ = compute_style_match_score(
                            query_style, image_style
                        )
                        style_boost = 0.05 * style_score
                
                scored_images.append((
                    image_id,
                    match_score + scene_boost + style_boost,
                ))
        
        # Sort by score and take top candidates
        scored_images.sort(key=lambda x: x[1], reverse=True)
        candidates = [img_id for img_id, _ in scored_images[:max_candidates]]
        
        if verbose:
            print(f"\n[Stage 1] {len(scored_images)} images matched attributes, "
                  f"passing top {len(candidates)} to Stage 2")
        
        return candidates
    
    def _stage2_dense_rerank(
        self,
        parsed: Dict[str, Any],
        candidates: List[int],
        k: int,
        alpha: float,
        beta: float,
        gamma: float,
        verbose: bool,
    ) -> List[Dict[str, Any]]:
        """
        Stage 2: Dense re-ranking using CLIP + attribute + scene scores.
        
        For each candidate, compute:
            1. CLIP text-image cosine similarity
            2. Attribute match fraction (re-computed for precision)
            3. Scene match score
        Combine via weighted sum and return top-k.
        """
        raw_query = parsed.get("raw_query", "")
        query_garments = parsed.get("garments", [])
        query_scene = parsed.get("scene")
        query_style = parsed.get("style_descriptor")
        
        if not candidates:
            if verbose:
                print("[Stage 2] No candidates to re-rank.")
            return []
        
        # Get CLIP similarities for candidates from ChromaDB
        clip_scores = {}
        if self._chroma_collection is not None:
            query_embedding = self._embed_text(raw_query).tolist()
            
            # Query ChromaDB for candidates
            candidate_ids = [str(c) for c in candidates]
            
            try:
                # ChromaDB query
                results = self._chroma_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=min(len(candidate_ids), self._chroma_collection.count()),
                )
                
                if results and results["ids"]:
                    for idx, img_id in enumerate(results["ids"][0]):
                        if results["distances"]:
                            # ChromaDB with cosine returns distance = 1 - similarity
                            sim = 1.0 - results["distances"][0][idx]
                            clip_scores[int(img_id)] = sim
            except Exception as e:
                if verbose:
                    print(f"  [WARN] ChromaDB query failed: {e}")
                    print("  Falling back to zero CLIP scores")
        
        # Build attribute lookup
        attr_grouped = {}
        if len(self._attr_index) > 0:
            for image_id, group in self._attr_index.groupby("image_id"):
                attr_grouped[image_id] = group.to_dict("records")
        
        # Scene lookup
        scene_lookup = {}
        if len(self._scene_index) > 0:
            for _, row in self._scene_index.iterrows():
                scene_lookup[row["image_id"]] = row["scene_label"]
        
        # Style lookup
        style_lookup = {}
        if len(self._style_index) > 0:
            for _, row in self._style_index.iterrows():
                style_lookup[row["image_id"]] = row["style_tag"]
        
        # Filename lookup
        filename_lookup = {}
        if len(self._image_meta) > 0:
            for _, row in self._image_meta.iterrows():
                filename_lookup[row["image_id"]] = row["filename"]
        
        # Score each candidate
        scored_results = []
        
        for image_id in candidates:
            # 1. CLIP similarity
            clip_sim = clip_scores.get(image_id, 0.0)
            
            # 2. Attribute match
            instances = attr_grouped.get(image_id, [])
            attr_match, attr_details = compute_attribute_match_score(
                query_garments, instances
            )
            
            # 3. Scene match
            image_scene = scene_lookup.get(image_id, "")
            scene_match, scene_reason = compute_scene_match_score(
                query_scene, image_scene
            )
            
            # 4. Style match
            image_style = style_lookup.get(image_id, "")
            style_match, style_reason = compute_style_match_score(
                query_style, image_style
            )
            
            # 5. Final weighted score
            final_score, breakdown = compute_final_score(
                clip_sim, attr_match, scene_match, style_match,
                alpha, beta, gamma
            )
            
            scored_results.append({
                "image_id": image_id,
                "filename": filename_lookup.get(image_id, f"{image_id}.jpg"),
                "score": final_score,
                "breakdown": breakdown,
                "attr_details": attr_details,
                "scene_label": image_scene,
                "scene_reason": scene_reason,
                "style_tag": image_style,
                "style_reason": style_reason,
            })
        
        # Sort by final score
        scored_results.sort(key=lambda x: x["score"], reverse=True)
        top_k = scored_results[:k]
        
        if verbose:
            print(f"\n[Stage 2] Re-ranked {len(scored_results)} candidates, "
                  f"returning top {len(top_k)}")
            print(f"  Weights: α={alpha}, β={beta}, γ={gamma}")
            for i, r in enumerate(top_k):
                b = r["breakdown"]
                print(f"\n  #{i+1} image_id={r['image_id']} "
                      f"score={r['score']:.4f}")
                print(f"    CLIP: {b['clip_weighted']:.4f} "
                      f"| Attr: {b['attr_weighted']:.4f} "
                      f"| Scene: {b['scene_weighted']:.4f} "
                      f"| Style: {b.get('style_match', 0):.2f}")
                if r["attr_details"].get("matched_slots"):
                    for m in r["attr_details"]["matched_slots"]:
                        print(f"    → Matched: {m['query_slot']} ↔ "
                              f"{m['matched_type']}({m['matched_color']})")
        
        return top_k
    
    def retrieve_clip_only(
        self,
        query: str,
        k: int = 10,
        verbose: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Vanilla CLIP-only baseline retrieval (no symbolic stage).
        
        This is the baseline the assignment tests against. Uses only CLIP
        cosine similarity with no attribute matching or scene filtering.
        Used in eval to demonstrate the improvement of the hybrid approach.
        """
        self._ensure_indexes_loaded()
        
        if self._chroma_collection is None:
            print("[ERROR] No embedding index available for CLIP-only retrieval.")
            return []
        
        query_embedding = self._embed_text(query).tolist()
        
        results = self._chroma_collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
        )
        
        if not results or not results["ids"]:
            return []
        
        output = []
        for idx, img_id in enumerate(results["ids"][0]):
            sim = 1.0 - results["distances"][0][idx] if results["distances"] else 0.0
            metadata = results["metadatas"][0][idx] if results["metadatas"] else {}
            
            output.append({
                "image_id": int(img_id),
                "filename": metadata.get("filename", f"{img_id}.jpg"),
                "score": sim,
                "breakdown": {
                    "clip_sim_raw": round(sim, 4),
                    "clip_sim_normalized": round((sim + 1) / 2, 4),
                    "clip_weighted": round(sim, 4),
                    "attr_match_raw": 0.0,
                    "attr_weighted": 0.0,
                    "scene_match_raw": 0.0,
                    "scene_weighted": 0.0,
                    "final_score": round(sim, 4),
                },
                "scene_label": "",
                "style_tag": metadata.get("style_tag", ""),
            })
        
        if verbose:
            print(f"\n[CLIP-Only Baseline] Top {k} for: {query}")
            for i, r in enumerate(output):
                print(f"  #{i+1} image_id={r['image_id']} "
                      f"clip_sim={r['score']:.4f}")
        
        return output


def main():
    """CLI interface for retrieval."""
    parser = argparse.ArgumentParser(description="Fashion image retrieval.")
    parser.add_argument(
        "--query", type=str, required=True,
        help="Natural language query."
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Number of results to return."
    )
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--baseline", action="store_true",
        help="Run vanilla CLIP-only baseline instead of hybrid."
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'."
    )
    args = parser.parse_args()

    retriever = Retriever(config_path=args.config, device=args.device)
    
    if args.baseline:
        results = retriever.retrieve_clip_only(args.query, k=args.k)
    else:
        results = retriever.retrieve(args.query, k=args.k)
    
    # Output as JSON for programmatic consumption
    print("\n" + "=" * 60)
    print("Results (JSON):")
    print(json.dumps(results, indent=2, default=str))


if __name__ == "__main__":
    main()
