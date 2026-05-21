"""Schemas for case-based skill memory nodes (JSON-serializable dicts)."""

from typing import Any, Dict, List, Optional

# Fields that must not appear on skill_nodes (evidence stays in candidate_segments).
FORBIDDEN_NODE_KEYS = frozenset({
    "node_type",
    "source_type",
    "trigger_state",
    "role_signal",
    "communication_signal",
    "action_bias",
    "evidence",
    "principle",
    "prefer",
    "avoid",
})

# ProAgent middle-level skills allowed in code_hint.
MIDDLE_LEVEL_SKILLS = frozenset({
    "pickup_onion",
    "pickup_tomato",
    "pickup_dish",
    "put_onion_in_pot",
    "put_tomato_in_pot",
    "fill_dish_with_soup",
    "deliver_soup",
    "place_obj_on_counter",
    "wait",
})

STATS_DEFAULT = {
    "support_count": 1,
    "utility": 0.5,
    "confidence": 0.5,
}

# Diverse case-memory categories for LLM extraction (stored on each node).
ALLOWED_MEMORY_TYPES = frozenset({
    "scoring_skill",
    "coordination_skill",
    "waiting_skill",
    "transition_skill",
    "failure_avoidance_skill",
    "recovery_skill",
})

CONTEXT_KEYS = (
    "layout",
    "agent_pair",
    "team_phase",
    "pot_status",
    "self_status",
    "teammate_status",
    "progress_status",
)


def empty_stats(
    support_count: int = 1,
    utility: float = 0.5,
    confidence: float = 0.5,
) -> Dict[str, Any]:
    return {
        "support_count": support_count,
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
    context: Dict[str, Any],
    keywords: List[str],
    content: str,
    code_hint: List[str],
    stats: Optional[Dict[str, Any]] = None,
    memory_type: Optional[str] = None,
) -> Dict[str, Any]:
    node: Dict[str, Any] = {
        "node_id": node_id,
        "context": context,
        "keywords": list(keywords),
        "content": content,
        "code_hint": list(code_hint),
        "stats": stats or empty_stats(),
    }
    if memory_type and memory_type in ALLOWED_MEMORY_TYPES:
        node["memory_type"] = memory_type
    return node
