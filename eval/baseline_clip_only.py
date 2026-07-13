"""
Vanilla CLIP-only baseline retrieval.

Standalone script for running the CLIP-only baseline independently of the
hybrid pipeline, for debugging and comparison purposes.

This is the approach the assignment explicitly flags as insufficient:
    - Single pooled embedding per image → no compositional binding
    - No per-garment attribute matching → "red shirt blue pants" and
      "blue shirt red pants" get similar embeddings
    - No structured scene/environment awareness

Usage:
    python eval/baseline_clip_only.py --query "A red tie and a white shirt" --k 5
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retriever.retrieve import Retriever


EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


def main():
    parser = argparse.ArgumentParser(description="CLIP-only baseline retrieval.")
    parser.add_argument(
        "--query", type=str, default=None,
        help="Single query to run. If not specified, runs all eval queries."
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
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'."
    )
    args = parser.parse_args()

    retriever = Retriever(config_path=args.config, device=args.device)
    
    queries = [args.query] if args.query else EVAL_QUERIES
    
    all_results = {}
    for query in queries:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        
        results = retriever.retrieve_clip_only(query, k=args.k, verbose=True)
        all_results[query] = results
    
    # Print summary
    print(f"\n{'='*60}")
    print("BASELINE SUMMARY")
    print(f"{'='*60}")
    for query, results in all_results.items():
        print(f"\n  {query}")
        for i, r in enumerate(results):
            print(f"    #{i+1} id={r['image_id']} score={r['score']:.4f}")


if __name__ == "__main__":
    main()
