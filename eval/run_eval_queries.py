"""
Evaluation harness: run all 5 evaluation queries through both the hybrid
retriever and the vanilla CLIP baseline, producing score breakdowns and
contact sheet images for side-by-side comparison.

The 5 evaluation queries from the assignment:
    1. "A person in a bright yellow raincoat."
    2. "Professional business attire inside a modern office."
    3. "Someone wearing a blue shirt sitting on a park bench."
    4. "Casual weekend outfit for a city walk."
    5. "A red tie and a white shirt in a formal setting."

These queries test different retrieval capabilities:
    Q1: Attribute-heavy (specific garment + color)
    Q2: Style + scene (formal attire + office environment)
    Q3: Attribute + scene + activity (blue shirt + park + sitting)
    Q4: Vibe/style + scene (casual + city — no explicit garments)
    Q5: Compositional (two garments with specific colors + formal)

Output:
    - eval/outputs/eval_results.json — full results with breakdowns
    - eval/outputs/contact_sheets/ — matplotlib grid per query (hybrid + baseline)
    - eval/outputs/eval_summary.md — human-readable summary for write-up

Usage:
    python eval/run_eval_queries.py [--config indexer/config.yaml] [--k 5]
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from retriever.retrieve import Retriever
from retriever.query_parser import parse_query


# The 5 assignment evaluation queries
EVAL_QUERIES = [
    {
        "id": "Q1",
        "query": "A person in a bright yellow raincoat.",
        "type": "attribute-heavy",
        "tests": "Specific garment (raincoat) + specific color (yellow). "
                 "Should rely heavily on symbolic attribute matching.",
    },
    {
        "id": "Q2",
        "query": "Professional business attire inside a modern office.",
        "type": "style + scene",
        "tests": "Formal style + office environment. No specific garment — "
                 "should rely on style tag + scene label + CLIP vibe.",
    },
    {
        "id": "Q3",
        "query": "Someone wearing a blue shirt sitting on a park bench.",
        "type": "attribute + scene + activity",
        "tests": "Specific garment+color (blue shirt) + environment (park) + "
                 "activity (sitting). Tests multi-signal fusion.",
    },
    {
        "id": "Q4",
        "query": "Casual weekend outfit for a city walk.",
        "type": "vibe/style + scene",
        "tests": "Pure vibe query — no explicit garments. Should lean on CLIP "
                 "cosine similarity + style tag (casual) + scene (urban).",
    },
    {
        "id": "Q5",
        "query": "A red tie and a white shirt in a formal setting.",
        "type": "compositional",
        "tests": "TWO garments with specific colors (red tie + white shirt) "
                 "plus formal style. This is the key compositionality test — "
                 "vanilla CLIP would confuse which color binds to which garment.",
    },
]


def run_evaluation(
    config_path: str = "indexer/config.yaml",
    k: int = 5,
    device: str = "auto",
    output_dir: str = "eval/outputs",
):
    """
    Run all evaluation queries through both hybrid and baseline retrievers.
    """
    project_root = Path(__file__).resolve().parent.parent
    out_dir = project_root / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    contact_dir = out_dir / "contact_sheets"
    contact_dir.mkdir(exist_ok=True)
    
    # Initialize retriever
    print("=" * 70)
    print("FASHION RETRIEVAL EVALUATION HARNESS")
    print("=" * 70)
    
    retriever = Retriever(config_path=config_path, device=device)
    
    all_results = {
        "timestamp": datetime.now().isoformat(),
        "config": config_path,
        "k": k,
        "queries": [],
    }
    
    summary_lines = [
        "# Evaluation Results Summary\n",
        f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}\n",
        f"**Top-k:** {k}\n\n",
    ]
    
    for q_info in EVAL_QUERIES:
        query = q_info["query"]
        qid = q_info["id"]
        
        print(f"\n{'='*70}")
        print(f"[{qid}] {query}")
        print(f"  Type: {q_info['type']}")
        print(f"  Tests: {q_info['tests']}")
        print(f"{'='*70}")
        
        # Parse query (for display)
        parsed = parse_query(query)
        
        # Run hybrid retrieval
        print(f"\n--- Hybrid Retriever ---")
        hybrid_results = retriever.retrieve(query, k=k, verbose=True)
        
        # Run CLIP-only baseline
        print(f"\n--- CLIP-Only Baseline ---")
        baseline_results = retriever.retrieve_clip_only(query, k=k, verbose=True)
        
        # Store results
        q_result = {
            "id": qid,
            "query": query,
            "type": q_info["type"],
            "parsed_query": parsed,
            "hybrid_results": hybrid_results,
            "baseline_results": baseline_results,
        }
        all_results["queries"].append(q_result)
        
        # Generate contact sheet
        _make_contact_sheet(
            q_info, hybrid_results, baseline_results,
            contact_dir, project_root, retriever.config
        )
        
        # Add to summary
        summary_lines.append(f"## {qid}: {query}\n")
        summary_lines.append(f"**Type:** {q_info['type']}\n\n")
        
        summary_lines.append("### Hybrid Results\n")
        summary_lines.append("| Rank | Image ID | Final Score | CLIP | Attr | Scene |\n")
        summary_lines.append("|------|----------|------------|------|------|-------|\n")
        for i, r in enumerate(hybrid_results):
            b = r.get("breakdown", {})
            summary_lines.append(
                f"| {i+1} | {r['image_id']} | {r['score']:.4f} | "
                f"{b.get('clip_weighted', 0):.4f} | "
                f"{b.get('attr_weighted', 0):.4f} | "
                f"{b.get('scene_weighted', 0):.4f} |\n"
            )
        
        summary_lines.append("\n### CLIP-Only Baseline\n")
        summary_lines.append("| Rank | Image ID | CLIP Score |\n")
        summary_lines.append("|------|----------|------------|\n")
        for i, r in enumerate(baseline_results):
            summary_lines.append(
                f"| {i+1} | {r['image_id']} | {r['score']:.4f} |\n"
            )
        summary_lines.append("\n---\n\n")
    
    # Save results JSON
    results_path = out_dir / "eval_results.json"
    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n✓ Results saved to {results_path}")
    
    # Save summary markdown
    summary_path = out_dir / "eval_summary.md"
    with open(summary_path, "w") as f:
        f.writelines(summary_lines)
    print(f"✓ Summary saved to {summary_path}")
    
    # Print final summary
    print("\n" + "=" * 70)
    print("EVALUATION COMPLETE")
    print("=" * 70)
    print(f"  Results: {results_path}")
    print(f"  Summary: {summary_path}")
    print(f"  Contact sheets: {contact_dir}")


def _make_contact_sheet(
    q_info: dict,
    hybrid_results: list,
    baseline_results: list,
    output_dir: Path,
    project_root: Path,
    config: dict,
):
    """
    Generate a matplotlib contact sheet showing hybrid vs baseline results.
    Falls back gracefully if images aren't available (prints paths instead).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError:
        print("  [WARN] matplotlib/PIL not available, skipping contact sheet.")
        return
    
    qid = q_info["id"]
    query = q_info["query"]
    k = max(len(hybrid_results), len(baseline_results))
    
    if k == 0:
        return
    
    fig, axes = plt.subplots(2, k, figsize=(4 * k, 10))
    fig.suptitle(f'{qid}: "{query}"', fontsize=14, fontweight="bold", y=0.98)
    
    if k == 1:
        axes = axes.reshape(2, 1)
    
    img_dirs = {
        "train": project_root / config["paths"]["images_train"],
        "val": project_root / config["paths"]["images_val"],
    }
    
    # Row 0: Hybrid results
    for col in range(k):
        ax = axes[0, col]
        if col < len(hybrid_results):
            r = hybrid_results[col]
            b = r.get("breakdown", {})
            
            # Try to load image
            img_loaded = False
            for split_dir in img_dirs.values():
                img_path = split_dir / r["filename"]
                if img_path.exists():
                    try:
                        img = Image.open(img_path).convert("RGB")
                        ax.imshow(img)
                        img_loaded = True
                        break
                    except Exception:
                        pass
            
            if not img_loaded:
                ax.text(0.5, 0.5, f"ID: {r['image_id']}\n{r['filename']}",
                       ha="center", va="center", transform=ax.transAxes,
                       fontsize=8)
            
            title = f"#{col+1} Score: {r['score']:.3f}\n"
            title += f"C:{b.get('clip_weighted',0):.2f} "
            title += f"A:{b.get('attr_weighted',0):.2f} "
            title += f"S:{b.get('scene_weighted',0):.2f}"
            ax.set_title(title, fontsize=8)
        
        ax.axis("off")
        if col == 0:
            ax.set_ylabel("Hybrid", fontsize=12, rotation=0, labelpad=50)
    
    # Row 1: Baseline results
    for col in range(k):
        ax = axes[1, col]
        if col < len(baseline_results):
            r = baseline_results[col]
            
            img_loaded = False
            for split_dir in img_dirs.values():
                img_path = split_dir / r["filename"]
                if img_path.exists():
                    try:
                        img = Image.open(img_path).convert("RGB")
                        ax.imshow(img)
                        img_loaded = True
                        break
                    except Exception:
                        pass
            
            if not img_loaded:
                ax.text(0.5, 0.5, f"ID: {r['image_id']}\n{r['filename']}",
                       ha="center", va="center", transform=ax.transAxes,
                       fontsize=8)
            
            ax.set_title(f"#{col+1} CLIP: {r['score']:.3f}", fontsize=8)
        
        ax.axis("off")
        if col == 0:
            ax.set_ylabel("CLIP Only", fontsize=12, rotation=0, labelpad=50)
    
    plt.tight_layout()
    out_path = output_dir / f"contact_sheet_{qid}.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Contact sheet saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Run evaluation queries.")
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    parser.add_argument(
        "--k", type=int, default=5,
        help="Number of results per query."
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        help="Device: 'cuda', 'cpu', or 'auto'."
    )
    parser.add_argument(
        "--output-dir", type=str, default="eval/outputs",
        help="Output directory for results."
    )
    args = parser.parse_args()

    run_evaluation(
        config_path=args.config,
        k=args.k,
        device=args.device,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
