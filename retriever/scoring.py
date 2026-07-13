"""
Scoring module for the two-stage retrieval pipeline.

Computes three sub-scores per candidate image and combines them into a
final retrieval score:

    score = α * clip_cosine_sim + β * attribute_match_fraction + γ * scene_match

Each sub-score is in [0, 1]. The weights (α, β, γ) are configurable via
config.yaml and were tuned against the 5 evaluation queries.

Sub-score details:
    1. clip_cosine_sim: CLIP text-image cosine similarity (from dense index)
    2. attribute_match_fraction: fraction of query garment slots that have
       matching instances in the image (from symbolic index)
    3. scene_match: 1.0 if scene label matches, 0.5 for adjacent scenes, 0.0 otherwise

The attribute_match_fraction uses PER-INSTANCE matching to solve the compositionality
problem. For "red tie and white shirt," we check that a red-colored instance of
type=tie AND a white-colored instance of type=shirt both exist in the same image,
rather than checking "red" and "white" and "tie" and "shirt" independently.
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexer.color_synonyms import colors_match, get_canonical_color


# Scene adjacency for partial credit scoring
# Adjacent scenes get 0.5 credit instead of 0.0
SCENE_ADJACENCY = {
    "office": {"home"},                    # Both indoor settings
    "home": {"office"},
    "urban_street": {"park"},              # Both outdoor
    "park": {"urban_street", "beach"},     # Outdoor
    "studio": set(),                       # Studio is distinct
    "runway": {"studio"},                  # Both fashion-specific
    "beach": {"park"},                     # Both outdoor/nature
    "other": set(),
}


def compute_attribute_match_score(
    query_garments: List[Dict[str, str]],
    image_instances: List[Dict[str, Any]],
) -> Tuple[float, Dict[str, Any]]:
    """
    Compute attribute match score with per-instance binding.
    
    This is the key mechanism that fixes CLIP's compositionality failure.
    Instead of checking whether an image contains "red" and "tie" independently
    (bag-of-tags), we check that a specific instance is BOTH red AND a tie.
    
    Args:
        query_garments: List of {type, color} from query parser
        image_instances: List of garment instances from attribute index,
                        each with keys: garment_type, color, attributes
    
    Returns:
        (match_fraction, details) where details shows which slots matched
    """
    if not query_garments:
        return 0.0, {"reason": "no_garments_in_query", "matches": []}
    
    matched_slots = []
    used_instances = set()  # Track which instances are already "claimed"
    
    for slot in query_garments:
        slot_type = slot.get("type", "").lower()
        slot_color = slot.get("color", "").lower()
        
        best_match = None
        best_score = 0.0
        
        for i, instance in enumerate(image_instances):
            if i in used_instances:
                continue
            
            inst_type = instance.get("garment_type", "").lower()
            inst_color = instance.get("color", "").lower()
            
            # Type matching (with synonyms)
            type_match = _garment_type_matches(slot_type, inst_type)
            if not type_match:
                continue
            
            # Color matching (with fuzzy synonym matching)
            if slot_color:
                color_matched, color_conf = colors_match(slot_color, inst_color)
                if color_matched:
                    match_score = 1.0
                elif not inst_color:
                    # No color annotation — partial credit
                    match_score = 0.5
                else:
                    match_score = 0.0
            else:
                # No color specified in query — type match alone is fine
                match_score = 0.8  # Slight penalty for no color constraint
            
            if match_score > best_score:
                best_score = match_score
                best_match = {
                    "instance_idx": i,
                    "query_slot": slot,
                    "matched_type": inst_type,
                    "matched_color": inst_color,
                    "score": match_score,
                }
        
        if best_match:
            matched_slots.append(best_match)
            used_instances.add(best_match["instance_idx"])
    
    # Fraction of query slots that found a match
    match_fraction = sum(m["score"] for m in matched_slots) / len(query_garments)
    
    return match_fraction, {
        "matched_slots": matched_slots,
        "total_query_slots": len(query_garments),
        "matched_count": len(matched_slots),
    }


def _garment_type_matches(query_type: str, instance_type: str) -> bool:
    """
    Check if a query garment type matches an instance garment type.
    Handles Fashionpedia's compound category names (e.g., "shirt, blouse").
    """
    if not query_type or not instance_type:
        return False
    
    # Direct match
    if query_type in instance_type or instance_type in query_type:
        return True
    
    # Check against Fashionpedia's compound names
    instance_parts = [p.strip() for p in instance_type.split(",")]
    for part in instance_parts:
        if query_type in part or part in query_type:
            return True
    
    # Synonym handling
    TYPE_SYNONYMS = {
        "shirt": ["shirt", "blouse", "button-down", "dress shirt"],
        "pants": ["pants", "trousers", "slacks", "chinos"],
        "jacket": ["jacket", "blazer"],
        "tie": ["tie", "necktie", "bow tie"],
        "top": ["top", "t-shirt", "tee", "sweatshirt"],
        "coat": ["coat", "overcoat", "trench coat"],
        "dress": ["dress", "gown"],
        "raincoat": ["raincoat", "coat", "jacket", "anorak", "windbreaker"],
        "sneakers": ["sneakers", "shoe", "shoes"],
        "boots": ["boots", "shoe", "shoes"],
    }
    
    for canonical, synonyms in TYPE_SYNONYMS.items():
        if query_type in synonyms and any(s in instance_type for s in synonyms):
            return True
        if any(s == query_type for s in synonyms) and instance_type in synonyms:
            return True
    
    return False


def compute_scene_match_score(
    query_scene: Optional[str],
    image_scene: Optional[str],
) -> Tuple[float, str]:
    """
    Compute scene match score with partial credit for adjacent scenes.
    
    Returns:
        (score, reason) where score ∈ {0.0, 0.5, 1.0}
    """
    if not query_scene:
        return 0.0, "no_scene_in_query"
    
    if not image_scene:
        return 0.0, "no_scene_label"
    
    q = query_scene.lower().strip()
    i = image_scene.lower().strip()
    
    if q == i:
        return 1.0, "exact_match"
    
    # Check adjacency for partial credit
    adjacent = SCENE_ADJACENCY.get(q, set())
    if i in adjacent:
        return 0.5, f"adjacent_scene ({i} ~ {q})"
    
    return 0.0, f"no_match ({i} != {q})"


def compute_style_match_score(
    query_style: Optional[str],
    image_style: Optional[str],
) -> Tuple[float, str]:
    """
    Compute style/formality match score.
    Used as a bonus/tiebreaker, not a primary scoring signal.
    """
    if not query_style or not image_style:
        return 0.0, "no_style_comparison"
    
    if query_style.lower() == image_style.lower():
        return 1.0, "exact_style_match"
    
    return 0.0, "style_mismatch"


def compute_final_score(
    clip_sim: float,
    attr_match: float,
    scene_match: float,
    style_match: float,
    alpha: float = 0.45,
    beta: float = 0.35,
    gamma: float = 0.20,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute the final weighted score for a candidate image.
    
    The style_match is folded into the attribute match with a small boost,
    since it's derived from the same symbolic data.
    
    Args:
        clip_sim: CLIP cosine similarity ∈ [-1, 1], normalized to [0, 1]
        attr_match: Attribute match fraction ∈ [0, 1]
        scene_match: Scene match score ∈ {0.0, 0.5, 1.0}
        style_match: Style match score ∈ {0.0, 1.0}
        alpha, beta, gamma: Scoring weights from config
    
    Returns:
        (final_score, breakdown)
    """
    # Normalize CLIP similarity from [-1, 1] to [0, 1]
    clip_normalized = (clip_sim + 1.0) / 2.0
    
    # Fold style match as a small boost to attribute match
    attr_boosted = min(1.0, attr_match + 0.1 * style_match)
    
    final = alpha * clip_normalized + beta * attr_boosted + gamma * scene_match
    
    breakdown = {
        "clip_sim_raw": round(clip_sim, 4),
        "clip_sim_normalized": round(clip_normalized, 4),
        "clip_weighted": round(alpha * clip_normalized, 4),
        "attr_match_raw": round(attr_match, 4),
        "attr_match_boosted": round(attr_boosted, 4),
        "attr_weighted": round(beta * attr_boosted, 4),
        "scene_match_raw": round(scene_match, 4),
        "scene_weighted": round(gamma * scene_match, 4),
        "style_match": round(style_match, 4),
        "final_score": round(final, 4),
    }
    
    return final, breakdown
