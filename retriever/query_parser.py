"""
Query parser: converts natural language fashion queries into structured JSON.

Extracts structured slots from free-text queries:
    - garments: list of {type, color} dicts
    - scene: environment/location descriptor
    - style_descriptor: overall style/vibe (casual, formal, etc.)
    - activity: what the person is doing (sitting, walking, etc.)

DESIGN DECISION: We use a rule-based parser with regex patterns rather than
an LLM API call. Tradeoffs:
    + No API key required, no latency, no cost, fully deterministic
    + Sufficient for the assignment's 5 evaluation queries
    - Less robust to creative/unusual phrasing than an LLM
    - Requires manual maintenance of garment/color/scene vocabularies

In production, this would be replaced by a structured-output LLM call (e.g.,
GPT-4o with function calling, or a fine-tuned smaller model) that can handle
the full diversity of natural language fashion descriptions. The structured
output schema would be identical — only the parser implementation changes.

Usage:
    from retriever.query_parser import parse_query
    parsed = parse_query("A red tie and a white shirt in a formal setting")
    # {'garments': [{'type': 'tie', 'color': 'red'}, {'type': 'shirt', 'color': 'white'}],
    #  'scene': None, 'style_descriptor': 'formal', 'activity': None}
"""

import re
from typing import Any, Dict, List, Optional


# ============================================================================
# Vocabulary lists for pattern matching
# ============================================================================

GARMENT_TYPES = [
    # Tops
    "shirt", "blouse", "top", "t-shirt", "tee", "sweatshirt", "sweater",
    "cardigan", "jacket", "blazer", "vest", "hoodie", "polo",
    "tank top", "crop top", "turtleneck", "henley",
    # Bottoms
    "pants", "trousers", "jeans", "shorts", "skirt", "leggings",
    "chinos", "slacks", "culottes",
    # Full body
    "dress", "jumpsuit", "romper", "suit", "overalls", "gown",
    # Outerwear
    "coat", "overcoat", "trench coat", "parka", "windbreaker",
    "raincoat", "cape", "poncho", "anorak",
    # Accessories
    "tie", "bow tie", "scarf", "belt", "hat", "cap", "beanie",
    "gloves", "watch", "glasses", "sunglasses", "bag", "purse",
    "handbag", "backpack", "shoe", "shoes", "boots", "sneakers",
    "heels", "sandals", "loafers", "socks", "stockings",
    # Generic
    "outfit", "attire", "clothes", "clothing", "wear",
]

# Sort by length (longest first) to match multi-word types before single-word
GARMENT_TYPES.sort(key=len, reverse=True)

COLOR_NAMES = [
    "red", "crimson", "scarlet", "maroon", "burgundy", "cherry", "ruby", "wine",
    "orange", "coral", "peach", "tangerine", "burnt orange", "rust",
    "yellow", "gold", "golden", "mustard", "lemon", "saffron", "bright yellow",
    "green", "olive", "emerald", "sage", "forest green", "lime", "mint", "teal",
    "hunter green", "army green", "khaki",
    "blue", "navy", "cobalt", "royal blue", "sky blue", "baby blue",
    "powder blue", "indigo", "azure", "cerulean", "denim",
    "purple", "violet", "lavender", "plum", "mauve", "lilac", "magenta",
    "pink", "rose", "blush", "salmon", "hot pink", "dusty pink",
    "brown", "tan", "beige", "camel", "chocolate", "coffee", "mocha", "taupe",
    "white", "ivory", "cream", "off-white",
    "black", "charcoal", "onyx",
    "gray", "grey", "silver", "slate",
    "metallic", "neon", "pastel", "bright", "light", "dark",
]

COLOR_NAMES.sort(key=len, reverse=True)

SCENE_KEYWORDS = {
    "office": ["office", "workplace", "cubicle", "desk", "boardroom",
               "meeting room", "conference", "corporate"],
    "urban_street": ["street", "city", "urban", "downtown", "sidewalk",
                     "city walk", "cityscape", "metropolitan", "town"],
    "park": ["park", "garden", "bench", "grass", "tree", "outdoor",
             "nature", "picnic", "lawn"],
    "home": ["home", "house", "living room", "bedroom", "kitchen",
             "apartment", "couch", "sofa", "indoors"],
    "studio": ["studio", "photoshoot", "backdrop", "plain background"],
    "runway": ["runway", "fashion show", "catwalk", "modeling"],
    "beach": ["beach", "ocean", "sea", "sand", "shore", "coastal",
              "seaside", "tropical"],
}

STYLE_KEYWORDS = {
    "formal": ["formal", "professional", "business", "elegant", "sophisticated",
               "dressy", "polished", "smart", "corporate", "executive"],
    "casual": ["casual", "relaxed", "laid-back", "everyday", "weekend",
               "comfortable", "effortless", "easygoing", "chill"],
    "sporty": ["sporty", "athletic", "active", "workout", "gym",
               "running", "fitness", "sportswear"],
    "bohemian": ["bohemian", "boho", "hippie", "free-spirited", "eclectic",
                 "artsy", "indie"],
    "streetwear": ["streetwear", "street style", "urban style", "hip-hop",
                   "skater"],
    "vintage": ["vintage", "retro", "classic", "old-school", "nostalgic",
                "timeless"],
    "minimalist": ["minimalist", "minimal", "clean", "simple", "understated"],
}

ACTIVITY_KEYWORDS = [
    "sitting", "standing", "walking", "running", "posing",
    "working", "reading", "eating", "drinking", "shopping",
    "cycling", "hiking", "dancing", "lounging", "commuting",
]


def parse_query(query: str) -> Dict[str, Any]:
    """
    Parse a natural language fashion query into structured slots.
    
    Args:
        query: Natural language fashion description
    
    Returns:
        Dict with keys:
            garments: List[Dict[str, str]] — [{type, color}, ...]
            scene: Optional[str] — environment category
            style_descriptor: Optional[str] — style/formality
            activity: Optional[str] — what the person is doing
            raw_query: str — original query for CLIP embedding
    """
    query_lower = query.lower().strip()
    
    # 1. Extract garments with colors
    garments = _extract_garments(query_lower)
    
    # 2. Extract scene
    scene = _extract_scene(query_lower)
    
    # 3. Extract style descriptor
    style = _extract_style(query_lower)
    
    # 4. Extract activity
    activity = _extract_activity(query_lower)
    
    return {
        "garments": garments,
        "scene": scene,
        "style_descriptor": style,
        "activity": activity,
        "raw_query": query,
    }


def _extract_garments(query: str) -> List[Dict[str, str]]:
    """
    Extract garment-color pairs from the query.
    
    Strategy: Find all garment type mentions, then look for color words
    in the nearby context (within ~3 words before the garment mention).
    This handles patterns like:
        - "red shirt" → {type: shirt, color: red}
        - "a bright yellow raincoat" → {type: raincoat, color: yellow}
        - "blue shirt and red tie" → [{type: shirt, color: blue}, {type: tie, color: red}]
    """
    garments = []
    used_positions = set()
    
    for garment in GARMENT_TYPES:
        # Find all occurrences of this garment type
        pattern = r'\b' + re.escape(garment) + r'[s]?\b'
        for match in re.finditer(pattern, query):
            start = match.start()
            
            # Skip if this position overlaps with an already-matched garment
            if any(start <= p <= match.end() for p in used_positions):
                continue
            
            used_positions.update(range(start, match.end()))
            
            # Look for color in the preceding context (up to 30 chars before)
            context_start = max(0, start - 30)
            prefix = query[context_start:start]
            
            color = _find_color_in_text(prefix)
            
            # Skip generic terms like "outfit", "attire" unless they have a color
            if garment in ("outfit", "attire", "clothes", "clothing", "wear"):
                if color:
                    garments.append({"type": garment, "color": color})
                # Don't add generic terms without color — they're not specific garments
                continue
            
            garments.append({"type": garment, "color": color or ""})
    
    return garments


def _find_color_in_text(text: str) -> Optional[str]:
    """Find the last (closest) color mention in a text fragment."""
    best_color = None
    best_pos = -1
    
    for color in COLOR_NAMES:
        pattern = r'\b' + re.escape(color) + r'\b'
        for match in re.finditer(pattern, text):
            if match.start() > best_pos:
                best_pos = match.start()
                best_color = color
    
    return best_color


def _extract_scene(query: str) -> Optional[str]:
    """Extract scene/environment from the query."""
    best_scene = None
    best_score = 0
    
    for scene, keywords in SCENE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            if kw in query:
                # Weight by keyword length (more specific = higher weight)
                score += len(kw)
        if score > best_score:
            best_score = score
            best_scene = scene
    
    return best_scene


def _extract_style(query: str) -> Optional[str]:
    """Extract style/formality descriptor from the query."""
    best_style = None
    best_score = 0
    
    for style, keywords in STYLE_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in query)
        if score > best_score:
            best_score = score
            best_style = style
    
    return best_style


def _extract_activity(query: str) -> Optional[str]:
    """Extract activity from the query."""
    for activity in ACTIVITY_KEYWORDS:
        if activity in query:
            return activity
    return None


# ============================================================================
# Demo / test
# ============================================================================

if __name__ == "__main__":
    test_queries = [
        "A person in a bright yellow raincoat.",
        "Professional business attire inside a modern office.",
        "Someone wearing a blue shirt sitting on a park bench.",
        "Casual weekend outfit for a city walk.",
        "A red tie and a white shirt in a formal setting.",
        "A woman in a floral dress walking through a garden.",
        "Dark navy blazer with khaki chinos at a corporate event.",
    ]
    
    import json
    for q in test_queries:
        print(f"\nQuery: {q}")
        parsed = parse_query(q)
        print(json.dumps(parsed, indent=2))
