# Neuro-Symbolic Fashion Retriever

A multimodal fashion image search engine that retrieves images from natural-language descriptions, handling garment attributes, environmental context, and stylistic "vibe." Built as a **two-stage neuro-symbolic hybrid** that outperforms vanilla CLIP on compositional queries.

## Why Not Just CLIP?

CLIP's compositional failure is a **binding problem**: a single pooled embedding can't track which color belongs to which garment. "Red shirt blue pants" and "blue shirt red pants" produce nearly identical CLIP embeddings.

This system solves binding at the data level using Fashionpedia's per-instance garment annotations as a symbolic index, and reserves CLIP for holistic style/vibe matching — the part of retrieval where dense embeddings actually excel.

## Architecture

```
                    ┌─────────────────────┐
                    │   Natural Language   │
                    │       Query          │
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │    Query Parser      │
                    │  (rule-based NLU)    │
                    └──────────┬──────────┘
                               │
              ┌────────────────┼────────────────┐
              │                │                 │
    ┌─────────▼──────┐ ┌──────▼───────┐ ┌──────▼───────┐
    │  Garment Slots  │ │ Scene Slot   │ │ Style Slot   │
    │ [{type, color}] │ │  (office)    │ │  (formal)    │
    └─────────┬──────┘ └──────┬───────┘ └──────┬───────┘
              │                │                 │
    ┌─────────▼──────────────────────────────────┘
    │ STAGE 1: Symbolic Candidate Generation
    │ (Per-instance attribute matching — fixes compositionality)
    │ → Produces bounded candidate set (≤200 images)
    └─────────┬──────────────────────────────────
              │
    ┌─────────▼──────────────────────────────────┐
    │ STAGE 2: Dense Re-ranking                   │
    │ score = α·CLIP_sim + β·attr_match + γ·scene │
    │ (CLIP handles vibe; attr handles binding)    │
    └─────────┬──────────────────────────────────┘
              │
    ┌─────────▼──────────┐
    │   Top-K Results     │
    │ (with score breakdown│
    │  per sub-component)  │
    └─────────────────────┘
```

### Three Parallel Indexes

| Index | Source | What it captures | Storage |
|-------|--------|-----------------|---------|
| **Symbolic Attributes** | Fashionpedia annotations | Garment type, color, silhouette per instance | Parquet |
| **Dense Embeddings** | CLIP ViT-B/32 | Holistic vibe, style, aesthetic | ChromaDB (HNSW) |
| **Scene Labels** | CLIP zero-shot + entropy filter | Environment (office/street/park/home/studio) | Parquet |

## Setup

### Prerequisites
- Python 3.10+
- ~4GB disk for Fashionpedia annotations + images
- GPU recommended but not required (CLIP inference runs on CPU, just slower)

### Installation

```bash
git clone <repo-url> && cd glance_assmt
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Download Fashionpedia

```bash
# Download annotations + subset of images for development
python data/download_fashionpedia.py --subset 500 --config indexer/config.yaml

# OR: download full dataset (annotations only, then images separately)
python data/download_fashionpedia.py --skip-images --config indexer/config.yaml
# Then download COCO 2017 images manually (see printed instructions)
```

**Dataset format**: Fashionpedia uses COCO-style JSON annotations with extended fields:
- `images`: list of `{id, file_name, width, height, ...}`
- `annotations`: list of `{id, image_id, category_id, attribute_ids, segmentation, bbox, area}`
- `categories`: 46 apparel categories (shirt, pants, jacket, ...)
- `attributes`: 294 fine-grained attributes (color, pattern, silhouette, fabric, ...)

See [Fashionpedia GitHub](https://github.com/cvdfoundation/fashionpedia) for full documentation.

### Build Indexes

Run these three scripts in order (each is independently runnable):

```bash
# 1. Symbolic attribute index (fast, CPU-only, ~2 min)
python indexer/build_attribute_index.py --config indexer/config.yaml

# 2. Dense CLIP embedding index (GPU recommended, ~10-30 min depending on corpus size)
python indexer/build_embedding_index.py --config indexer/config.yaml --device auto

# 3. Scene pseudo-labels (GPU recommended, ~10-30 min)
python indexer/build_scene_index.py --config indexer/config.yaml --device auto
```

### Run Retrieval

```bash
# Single query
python retriever/retrieve.py --query "A red tie and a white shirt in a formal setting" --k 5

# CLIP-only baseline (for comparison)
python retriever/retrieve.py --query "A red tie and a white shirt" --k 5 --baseline
```

### Run Evaluation

```bash
# Full eval: 5 queries × 2 systems (hybrid + baseline) with contact sheets
python eval/run_eval_queries.py --k 5 --config indexer/config.yaml

# Outputs:
#   eval/outputs/eval_results.json     — full results with score breakdowns
#   eval/outputs/eval_summary.md       — human-readable summary
#   eval/outputs/contact_sheets/       — side-by-side visual comparisons
```

## Evaluation Queries

| ID | Query | Type | What's being tested |
|----|-------|------|-------------------|
| Q1 | "A person in a bright yellow raincoat." | Attribute-heavy | Garment + color matching |
| Q2 | "Professional business attire inside a modern office." | Style + Scene | Formality tag + environment |
| Q3 | "Someone wearing a blue shirt sitting on a park bench." | Multi-signal | Attribute + scene + activity |
| Q4 | "Casual weekend outfit for a city walk." | Vibe/style | CLIP holistic matching |
| Q5 | "A red tie and a white shirt in a formal setting." | Compositional | Per-instance color binding |

## Project Structure

```
glance_assmt/
├── data/
│   ├── download_fashionpedia.py    — Dataset download & prep
│   └── __init__.py
├── indexer/
│   ├── build_attribute_index.py    — Symbolic garment attribute index
│   ├── build_embedding_index.py    — Dense CLIP embedding index
│   ├── build_scene_index.py        — Scene pseudo-label index
│   ├── color_synonyms.py           — Color fuzzy-matching table
│   ├── config.yaml                 — Central configuration
│   └── __init__.py
├── retriever/
│   ├── query_parser.py             — NL query → structured slots
│   ├── retrieve.py                 — Two-stage retrieval pipeline
│   ├── scoring.py                  — Per-instance scoring + fusion
│   └── __init__.py
├── eval/
│   ├── run_eval_queries.py         — Full evaluation harness
│   ├── baseline_clip_only.py       — Standalone CLIP baseline
│   ├── make_contact_sheets.py      — Contact sheet image generation
│   └── __init__.py
├── docs/
│   └── writeup.md                  — Submission write-up (approaches, design, future work)
├── requirements.txt
├── .gitignore
└── README.md
```

## Scalability

The system is designed to scale toward ~1M images without architectural changes:

| Component | Current | At Scale |
|-----------|---------|----------|
| Symbolic index | Parquet via pandas | DuckDB or SQLite (same query API) |
| Dense index | ChromaDB (HNSW) | FAISS IVF + on-disk, or Pinecone/Milvus |
| Stage 1 filtering | DataFrame groupby | SQL query with indexes |
| Stage 2 re-rank | Bounded candidate set (≤200) | Same — ANN search is O(log N) |

The key scalability property: Stage 1 **filters** the corpus to a bounded candidate set, so Stage 2 (dense CLIP re-ranking) never scans the full corpus. This is the classic IR pattern (sparse candidate generation → dense re-ranking) that scales to production corpora.

## Design Decisions & Simplifications

Each of these is an **intentional scope decision** with a stated production upgrade path:

1. **Ground-truth annotations as "detected" attributes**: We use Fashionpedia's human annotations rather than training a garment detector. **Production path**: Train Mask-RCNN + attribute classifier on Fashionpedia, deploy as preprocessing on new images.

2. **CLIP zero-shot for scene labeling**: Noisy, especially on studio shots (which dominate Fashionpedia). **Production path**: Fine-tune on Places365, or use a dedicated scene classifier.

3. **Rule-based query parser**: Deterministic, no API key needed, sufficient for eval queries. **Production path**: LLM with structured output (GPT-4o function calling or fine-tuned smaller model).

4. **Hand-curated color synonym table**: ~50 groups, handles common fashion colors. **Production path**: Learned color embedding space or NLP-based color extraction.

5. **Supplementary images for environment diversity**: Fashionpedia is mostly studio shots. **Production path**: Build on a corpus with natural background diversity (street-style photography, lifestyle images).

## License

This project is for academic/assignment purposes. Fashionpedia is licensed under CC BY 4.0.
