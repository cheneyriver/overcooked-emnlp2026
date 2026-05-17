"""Minimal schemas for skill node extraction (dict-based, JSON-serializable)."""

from typing import Any, Dict, List, Optional

ALLOWED_NODE_TYPES = frozenset({"scoring", "avoid_waste"})
FORBIDDEN_NODE_KEYS = frozenset({
    "role_signal",
    "communication_signal",
    "action_bias",
    "prefer",
    "avoid",
    "evidence",
})

PRIMITIVE_SKILLS = frozenset({
    "pickup_onion",
    "pickup_tomato",
    "pickup_dish",
    "put_onion_in_pot",
    "put_tomato_in_pot",
    "fill_dish_with_soup",
    "deliver_soup",
    "place_obj_on_counter",
    "place_onion_on_counter",
    "wait",
    "wait(1)",
})

STATS_DEFAULT = {
    "support_count": 1,
    "success_count": 0,
    "waste_count": 0,
    "utility": 0.0,
    "confidence": 0.5,
}


def empty_stats(
    support_count: int = 1,
    success_count: int = 0,
    waste_count: int = 0,
    utility: float = 0.0,
    confidence: float = 0.5,
) -> Dict[str, Any]:
    return {
        "support_count": support_count,
        "success_count": success_count,
        "waste_count": waste_count,
        "utility": utility,
        "confidence": confidence,
    }


def make_candidate_segment(
    segment_id: str,
    segment_type: str,
    timestep_range: List[int],
    summary: str,
    signals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "segment_id": segment_id,
        "segment_type": segment_type,
        "timestep_range": timestep_range,
        "summary": summary,
        "signals": signals or {},
    }


def make_skill_node(
    node_id: str,
    node_type: str,
    context: Dict[str, Any],
    principle: str,
    stats: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    return {
        "node_id": node_id,
        "node_type": node_type,
        "context": context,
        "principle": principle,
        "stats": stats or empty_stats(),
    }
