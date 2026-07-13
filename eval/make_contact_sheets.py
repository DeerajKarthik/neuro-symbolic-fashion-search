"""
Generate contact sheet (image grid) visualizations for retrieval results.

Standalone utility for creating publication-quality contact sheets from
retrieval results. Used by the eval harness and can also be called directly.

Usage:
    python eval/make_contact_sheets.py --results eval/outputs/eval_results.json
"""

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_contact_sheet(
    query: str,
    hybrid_results: list,
    baseline_results: list,
    output_path: Path,
    image_dirs: dict,
    title_prefix: str = "",
):
    """
    Create a side-by-side contact sheet: hybrid vs baseline.
    
    Args:
        query: The search query (used as title)
        hybrid_results: List of result dicts from hybrid retriever
        baseline_results: List of result dicts from baseline
        output_path: Where to save the PNG
        image_dirs: Dict of split -> image directory paths
        title_prefix: Optional prefix for the title (e.g., "Q1")
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from PIL import Image
    except ImportError:
        print("[WARN] matplotlib/PIL not available. Install them for contact sheets.")
        return
    
    k = max(len(hybrid_results), len(baseline_results), 1)
    
    fig, axes = plt.subplots(2, k, figsize=(3.5 * k, 9))
    
    title = f'{title_prefix}: "{query}"' if title_prefix else f'"{query}"'
    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99, wrap=True)
    
    if k == 1:
        axes = axes.reshape(2, 1)
    
    row_labels = ["Hybrid (Ours)", "CLIP-Only Baseline"]
    result_sets = [hybrid_results, baseline_results]
    
    for row, (label, results) in enumerate(zip(row_labels, result_sets)):
        for col in range(k):
            ax = axes[row, col]
            
            if col < len(results):
                r = results[col]
                
                # Try to load and display image
                img_loaded = False
                for split_dir in image_dirs.values():
                    img_path = split_dir / r.get("filename", "")
                    if img_path.exists():
                        try:
                            img = Image.open(img_path).convert("RGB")
                            # Resize for consistent display
                            img.thumbnail((400, 400))
                            ax.imshow(img)
                            img_loaded = True
                            break
                        except Exception:
                            pass
                
                if not img_loaded:
                    ax.text(
                        0.5, 0.5,
                        f"Image: {r.get('image_id', '?')}\n"
                        f"{r.get('filename', 'N/A')}",
                        ha="center", va="center",
                        transform=ax.transAxes,
                        fontsize=9, family="monospace",
                        bbox=dict(boxstyle="round", facecolor="#f0f0f0"),
                    )
                
                # Build title with score breakdown
                b = r.get("breakdown", {})
                if row == 0:  # Hybrid
                    title_text = (
                        f"#{col+1}  Total: {r.get('score', 0):.3f}\n"
                        f"CLIP: {b.get('clip_weighted', 0):.3f}  "
                        f"Attr: {b.get('attr_weighted', 0):.3f}  "
                        f"Scene: {b.get('scene_weighted', 0):.3f}"
                    )
                else:  # Baseline
                    title_text = f"#{col+1}  CLIP sim: {r.get('score', 0):.3f}"
                
                ax.set_title(title_text, fontsize=7, pad=3)
            
            ax.axis("off")
        
        # Row label
        axes[row, 0].annotate(
            label, xy=(-0.15, 0.5), xycoords="axes fraction",
            fontsize=10, fontweight="bold", rotation=90,
            ha="center", va="center",
        )
    
    plt.tight_layout(rect=[0.05, 0.02, 1, 0.95])
    fig.savefig(output_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  Contact sheet saved: {output_path}")


def make_all_contact_sheets(results_path: str, config_path: str = "indexer/config.yaml"):
    """Generate contact sheets from saved eval results JSON."""
    project_root = Path(__file__).resolve().parent.parent
    
    with open(project_root / results_path) as f:
        all_results = json.load(f)
    
    with open(project_root / config_path) as f:
        config = yaml.safe_load(f)
    
    image_dirs = {
        "train": project_root / config["paths"]["images_train"],
        "val": project_root / config["paths"]["images_val"],
    }
    
    output_dir = (project_root / results_path).parent / "contact_sheets"
    output_dir.mkdir(exist_ok=True)
    
    for q_result in all_results.get("queries", []):
        qid = q_result["id"]
        query = q_result["query"]
        hybrid = q_result.get("hybrid_results", [])
        baseline = q_result.get("baseline_results", [])
        
        out_path = output_dir / f"contact_sheet_{qid}.png"
        make_contact_sheet(
            query, hybrid, baseline, out_path, image_dirs, title_prefix=qid
        )


def main():
    parser = argparse.ArgumentParser(description="Generate contact sheet images.")
    parser.add_argument(
        "--results", type=str, default="eval/outputs/eval_results.json",
        help="Path to eval results JSON."
    )
    parser.add_argument(
        "--config", type=str, default="indexer/config.yaml",
        help="Path to config YAML."
    )
    args = parser.parse_args()

    make_all_contact_sheets(args.results, args.config)


if __name__ == "__main__":
    main()
