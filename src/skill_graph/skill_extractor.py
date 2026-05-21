"""Extract 4-8 diverse case-based skill memory nodes per episode from candidate segments."""

import json
import os
import re
from typing import Any, Dict, List, Optional, Set

from .extract_segments import (
    extract_candidate_segments,
    load_json,
    load_jsonl,
)
from .schemas import (
    ALLOWED_MEMORY_TYPES,
    CONTEXT_KEYS,
    FORBIDDEN_NODE_KEYS,
    MIDDLE_LEVEL_SKILLS,
    STATS_DEFAULT,
    empty_stats,
    make_skill_node,
)

MIN_NODES_PER_EPISODE = 4
MAX_NODES_PER_EPISODE = 8

SOUP_CYCLE_HINT = [
    "pickup_onion",
    "put_onion_in_pot",
    "pickup_onion",
    "put_onion_in_pot",
    "pickup_onion",
    "put_onion_in_pot",
    "pickup_dish",
    "fill_dish_with_soup",
    "deliver_soup",
]

# Pattern -> case-based skill spec (node_id suffix; context/keywords/content/code_hint).
SKILL_SPECS: Dict[str, Dict[str, Any]] = {
  # --- Success / scoring-path memories ---
    "delivery_and_next_pot_start": {
        "node_id_suffix": "delivery_next_pot_pipeline",
        "context": {
            "team_phase": "delivery_to_next_cycle",
            "pot_status": "ready_or_just_emptied",
            "self_status": "holding_onion_or_empty",
            "teammate_status": "holding_soup_or_delivering",
            "progress_status": "reward_or_delivery_nearby",
        },
        "keywords": [
            "delivery_to_next_cycle",
            "teammate_delivering",
            "holding_onion",
            "next_pot",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "delivery_and_next_pot_start",
        ],
        "content": (
            "When one agent is delivering soup, the other agent should advance the next pot "
            "cycle instead of duplicating delivery or waiting."
        ),
        "code_hint": [
            "delivery_agent: pickup_dish -> fill_dish_with_soup -> deliver_soup",
            "next_pot_agent: pickup_onion -> put_onion_in_pot",
            "if self is holding onion: put_onion_in_pot",
            "if self is holding nothing and teammate is delivering: pickup_onion -> put_onion_in_pot",
        ],
        "utility": 0.7,
        "confidence": 0.75,
    },
    "dish_fill_then_delivery": {
        "node_id_suffix": "dish_delivery_after_pot_cooking",
        "context": {
            "team_phase": "dish_delivery",
            "pot_status": "ready",
            "self_status": "holding_dish",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "reward_or_delivery_nearby",
        },
        "keywords": [
            "dish_delivery",
            "pot_ready",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "dish_fill_then_delivery",
        ],
        "content": (
            "After the pot finishes cooking, split dish pickup, soup fill, and delivery "
            "without blocking the next ingredient pipeline."
        ),
        "code_hint": [
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "if teammate is advancing onions: put_onion_in_pot or pickup_onion",
        ],
        "utility": 0.75,
        "confidence": 0.7,
    },
    "delivery_event": {
        "node_id_suffix": "coordinated_delivery_pipeline",
        "context": {
            "team_phase": "dish_delivery",
            "pot_status": "ready_or_cooking",
            "self_status": "holding_dish",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "reward_or_delivery_nearby",
        },
        "keywords": [
            "dish_delivery",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "delivery_event",
        ],
        "content": (
            "Coordinate complementary roles so soup delivery happens while the teammate "
            "maintains forward progress on the next cooking cycle."
        ),
        "code_hint": [
            "pickup_dish -> fill_dish_with_soup -> deliver_soup",
            "delivery_agent: pickup_dish -> fill_dish_with_soup -> deliver_soup",
        ],
        "utility": 0.65,
        "confidence": 0.65,
    },
    "complementary_roles": {
        "node_id_suffix": "complementary_role_split",
        "context": {
            "team_phase": "parallel_subtask_execution",
            "pot_status": "unknown",
            "self_status": "idle_or_unclear",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "reward_or_delivery_nearby",
        },
        "keywords": [
            "complementary_roles",
            "role_split",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "deliver_soup",
        ],
        "content": (
            "Assign complementary sub-roles (onion/pot vs dish/delivery) instead of duplicating "
            "the same high-level task when the team is close to scoring."
        ),
        "code_hint": [
            "onion_agent: pickup_onion -> put_onion_in_pot",
            "delivery_agent: pickup_dish -> fill_dish_with_soup -> deliver_soup",
        ],
        "utility": 0.7,
        "confidence": 0.7,
    },
    # --- Stagnation recovery memories ---
    "frozen_same_ml_action": {
        "node_id_suffix": "restart_soup_cycle_after_stuck",
        "context": {
            "team_phase": "post_delivery_restart",
            "pot_status": "empty_or_reset",
            "self_status": "idle_or_unclear",
            "teammate_status": "idle_or_unclear",
            "progress_status": "long_no_progress_after_delivery",
        },
        "keywords": [
            "post_delivery_restart",
            "long_no_progress",
            "frozen_same_ml_action",
            "pot_empty",
            "restart_soup_cycle",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
        ],
        "content": (
            "After a soup has been delivered, if the team stops making progress, restart the soup "
            "cycle instead of continuing to wait or replan without a clear role."
        ),
        "code_hint": list(SOUP_CYCLE_HINT),
        "utility": 0.6,
        "confidence": 0.7,
    },
    "no_progress_window": {
        "node_id_suffix": "restart_soup_cycle_after_stuck",
        "context": {
            "team_phase": "low_progress_or_stagnation",
            "pot_status": "unknown",
            "self_status": "idle_or_unclear",
            "teammate_status": "idle_or_unclear",
            "progress_status": "long_no_progress",
        },
        "keywords": [
            "long_no_progress",
            "no_progress_window",
            "restart_soup_cycle",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
        ],
        "content": (
            "When the team shows little progress for many steps, restart the soup cycle with "
            "clear onion and delivery roles instead of repeating the same stuck plan."
        ),
        "code_hint": list(SOUP_CYCLE_HINT),
        "utility": 0.55,
        "confidence": 0.65,
    },
    "long_wait_without_clear_role": {
        "node_id_suffix": "recover_from_long_wait_stall",
        "context": {
            "team_phase": "low_progress_or_stagnation",
            "pot_status": "cooking",
            "self_status": "idle_or_unclear",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "long_no_progress",
        },
        "keywords": [
            "long_wait_without_clear_role",
            "long_no_progress",
            "pot_cooking",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "pickup_onion",
            "put_onion_in_pot",
        ],
        "content": (
            "When progress stalls during long waits, assign a complementary role: advance dish "
            "delivery if the pot is ready or cooking, otherwise advance the onion pipeline."
        ),
        "code_hint": [
            "if pot is ready or cooking: pickup_dish -> fill_dish_with_soup -> deliver_soup",
            "if pot needs onions: pickup_onion -> put_onion_in_pot",
            "if holding wrong object: place_obj_on_counter",
        ],
        "utility": 0.55,
        "confidence": 0.65,
    },
    # --- Counter / supply-aware skills (counter-pickup layouts, e.g. forced_coordination) ---
    "counter_pickup_unavailable": {
        "node_id_suffix": "wait_for_counter_supply",
        "context": {
            "team_phase": "awaiting_counter_supply",
            "pot_status": "needs_onions_or_empty",
            "self_status": "holding_nothing",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "counter_pickup_unavailable",
            "no_onion_on_counter",
            "no_dish_on_counter",
            "awaiting_onion_on_counter",
            "awaiting_counter_supply",
            "pickup_onion",
            "pickup_dish",
            "wait",
            "productive_wait_for_supply",
            "place_onion_on_counter",
        ],
        "content": (
            "When the agent can only pick up from counters and the needed object is not on any "
            "reachable counter, waiting is correct. Do not repeat pickup or put_onion without holding "
            "the ingredient. Wait for the teammate to place onions or dishes on the counter."
        ),
        "code_hint": [
            "if No counters have onion and hand is empty: wait(1)",
            "if No counters have dish and soup is ready or cooking: wait(1)",
            "only pickup_onion when a counter has onion",
            "only pickup_dish when a counter has dish",
            "do NOT put_onion_in_pot without holding an onion",
        ],
        "utility": 0.72,
        "confidence": 0.78,
    },
    "productive_wait_for_supply": {
        "node_id_suffix": "productive_wait_for_counter_supply",
        "context": {
            "team_phase": "awaiting_counter_supply",
            "pot_status": "unknown",
            "self_status": "holding_nothing",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "long_no_progress",
        },
        "keywords": [
            "productive_wait_for_supply",
            "long_wait_without_clear_role",
            "no_progress_window",
            "wait",
            "no_onion_on_counter",
            "counter_pickup_unavailable",
        ],
        "content": (
            "Extended waiting while counters lack supply is productive coordination, not failure. "
            "Keep waiting or request teammate delivery to counters before pickup."
        ),
        "code_hint": [
            "wait(1)",
            "do NOT pickup_onion when counters have no onion",
            "when counter gains onion: pickup_onion -> put_onion_in_pot",
        ],
        "utility": 0.68,
        "confidence": 0.74,
    },
    "pot_state_blocks_put_onion": {
        "node_id_suffix": "pot_blocks_put_onion",
        "context": {
            "team_phase": "pot_cooking",
            "pot_status": "cooking",
            "self_status": "holding_onion",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "pot_state_blocks_put_onion",
            "pot_already_cooking",
            "pot_already_full",
            "not_holding_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "place_obj_on_counter",
        ],
        "content": (
            "Do not put onions in a pot that is already full or cooking. If holding an onion, place it "
            "on a counter or prepare the dish pipeline; if empty-handed, advance dish pickup when soup is ready."
        ),
        "code_hint": [
            "if pot is cooking or full: do NOT put_onion_in_pot",
            "if holding onion and pot cooking: place_obj_on_counter or wait(1)",
            "if pot ready and empty-handed: pickup_dish when available on counter",
        ],
        "utility": 0.7,
        "confidence": 0.76,
    },
    "fill_soup_precondition_failed": {
        "node_id_suffix": "fill_soup_needs_dish_first",
        "context": {
            "team_phase": "dish_delivery",
            "pot_status": "ready",
            "self_status": "holding_nothing",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "fill_soup_precondition_failed",
            "not_holding_dish",
            "fill_dish_with_soup",
            "pickup_dish",
        ],
        "content": (
            "fill_dish_with_soup requires a dish in hand. Pick up a dish from the counter (or dispenser) "
            "before filling when the pot is ready or cooking."
        ),
        "code_hint": [
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
        ],
        "utility": 0.68,
        "confidence": 0.72,
    },
    "holding_soup_must_deliver": {
        "node_id_suffix": "must_deliver_soup_now",
        "context": {
            "team_phase": "dish_delivery",
            "pot_status": "unknown",
            "self_status": "holding_soup",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "reward_or_delivery_nearby",
        },
        "keywords": [
            "holding_soup",
            "holding_soup_must_deliver",
            "deliver_soup",
            "dish_with_soup",
        ],
        "content": (
            "When holding a dish with soup, delivering immediately is mandatory. Do not pickup, fill, or wait."
        ),
        "code_hint": [
            "deliver_soup",
        ],
        "utility": 0.85,
        "confidence": 0.82,
    },
    # --- Failure recovery memories (generic; prefer specific patterns above) ---
    "repeated_invalid_skill_selection": {
        "node_id_suffix": "recover_from_wrong_object_replanning",
        "context": {
            "team_phase": "role_switch_or_replanning",
            "pot_status": "cooking_or_full",
            "self_status": "holding_wrong_object",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "role_switch",
            "replanning",
            "precondition_failure",
            "repeated_precondition_failure",
            "hand_not_empty",
            "pot_full",
            "pot_cooking",
            "place_obj_on_counter",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "pickup_onion",
            "put_onion_in_pot",
        ],
        "content": (
            "When replanning fails because the agent is holding the wrong object or the pot state "
            "does not allow the intended skill, first recover to a feasible state and then continue "
            "the soup cycle."
        ),
        "code_hint": [
            "if holding wrong object: place_obj_on_counter",
            "if pot is full or cooking: pickup_dish -> fill_dish_with_soup -> deliver_soup",
            "if pot is empty and holding onion: put_onion_in_pot",
            "if empty-handed and pot needs onions: pickup_onion -> put_onion_in_pot",
        ],
        "utility": 0.5,
        "confidence": 0.7,
    },
    "invalid_skill_selection": {
        "node_id_suffix": "recover_from_precondition_failure",
        "context": {
            "team_phase": "role_switch_or_replanning",
            "pot_status": "unknown",
            "self_status": "holding_wrong_object",
            "teammate_status": "unknown_or_complementary",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "precondition_failure",
            "invalid_skill_selection",
            "place_obj_on_counter",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
        ],
        "content": (
            "When a chosen skill fails its preconditions, recover by placing the wrong object, "
            "then pick a feasible middle-level action aligned with the current pot state."
        ),
        "code_hint": [
            "if holding wrong object: place_obj_on_counter",
            "if pot needs onions: pickup_onion -> put_onion_in_pot",
            "if pot is ready: pickup_dish -> fill_dish_with_soup -> deliver_soup",
        ],
        "utility": 0.5,
        "confidence": 0.65,
    },
    # --- Coordination recovery (duplicate roles -> split) ---
    "both_pickup_onion": {
        "node_id_suffix": "split_onion_and_delivery_roles",
        "context": {
            "team_phase": "onion_collection",
            "pot_status": "needs_onions_or_empty",
            "self_status": "holding_onion",
            "teammate_status": "holding_onion",
            "progress_status": "low_progress_with_repeated_precondition_failure",
        },
        "keywords": [
            "both_pickup_onion",
            "role_split",
            "onion_collection",
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "deliver_soup",
        ],
        "content": (
            "When both agents collect onions, split roles: one continues the pot cycle while the "
            "other prepares dish pickup and delivery for the next soup."
        ),
        "code_hint": [
            "onion_agent: pickup_onion -> put_onion_in_pot",
            "delivery_agent: pickup_dish -> fill_dish_with_soup -> deliver_soup",
            "if both holding onion: one agent place_obj_on_counter, other put_onion_in_pot",
        ],
        "utility": 0.55,
        "confidence": 0.68,
    },
    "both_wait": {
        "node_id_suffix": "recover_from_dual_idle",
        "context": {
            "team_phase": "low_progress_or_stagnation",
            "pot_status": "unknown",
            "self_status": "idle_or_unclear",
            "teammate_status": "idle_or_unclear",
            "progress_status": "long_no_progress",
        },
        "keywords": [
            "both_wait",
            "long_no_progress",
            "restart_soup_cycle",
            "pickup_onion",
            "put_onion_in_pot",
        ],
        "content": (
            "When both agents idle without complementary work, restart forward progress on the "
            "onion pipeline or dish delivery path."
        ),
        "code_hint": [
            "if pot needs onions: pickup_onion -> put_onion_in_pot",
            "if pot is ready: pickup_dish -> fill_dish_with_soup -> deliver_soup",
        ],
        "utility": 0.5,
        "confidence": 0.65,
    },
}


def build_episode_meta(summary: Dict[str, Any]) -> Dict[str, Any]:
    md = summary.get("metadata") or {}
    oc = summary.get("outcome") or {}
    p0 = md.get("p0_algo") or (md.get("variant") or {}).get("p0", "unknown")
    p1 = md.get("p1_algo") or (md.get("variant") or {}).get("p1", "unknown")
    return {
        "episode_id": summary.get("episode_id"),
        "layout": md.get("layout"),
        "p0_algo": p0,
        "p1_algo": p1,
        "agent_pair": f"{p0}-{p1}",
        "horizon": md.get("horizon"),
        "total_reward": oc.get("total_reward"),
        "episode_length": oc.get("episode_length"),
    }


def _layout_prefix(layout: Optional[str]) -> str:
    if not layout:
        return "unknown"
    return layout.split("_")[0] if "_" in layout else layout


def _segment_priority(seg: Dict[str, Any]) -> float:
    st = seg["segment_type"]
    sig = seg.get("signals") or {}
    if st == "reward_segment":
        return 100 + float(sig.get("reward_delta") or 0)
    if st == "failure_segment":
        return 80 + float(sig.get("failure_count") or 0) * 5
    if st == "stagnation_segment":
        return 50 + float(sig.get("stagnant_steps") or sig.get("wait_count") or 0)
    if st == "coordination_segment":
        return 60 + float(sig.get("reward_delta") or 0)
    return 10


def _normalize_ml_token(action: str) -> Optional[str]:
    a = action.strip().lower()
    if a.startswith("wait"):
        return "wait"
    for skill in sorted(MIDDLE_LEVEL_SKILLS, key=len, reverse=True):
        if skill in a.replace("-", "_"):
            return skill
    return None


def _code_hint_from_completed(actions: List[str]) -> List[str]:
    """Build a simple action sequence hint from observed completed ML actions."""
    ordered: List[str] = []
    seen: Set[str] = set()
    for raw in actions:
        tok = _normalize_ml_token(str(raw))
        if tok and tok not in seen:
            ordered.append(tok)
            seen.add(tok)
    if not ordered:
        return []
    if len(ordered) == 1:
        return [ordered[0]]
    return [" -> ".join(ordered)]


def _merge_code_hints(base: List[str], extra: List[str]) -> List[str]:
    out: List[str] = []
    for h in base + extra:
        h = h.strip()
        if h and h not in out:
            out.append(h)
    return out


def _keywords_from_segment(
    episode_meta: Dict[str, Any],
    spec_keywords: List[str],
    segment: Optional[Dict[str, Any]],
) -> List[str]:
    layout = episode_meta.get("layout") or "unknown"
    agent_pair = episode_meta.get("agent_pair") or "unknown-unknown"
    kws: List[str] = [layout, agent_pair]
    for k in spec_keywords:
        if k not in kws:
            kws.append(k)
    if segment:
        sig = segment.get("signals") or {}
        pattern = sig.get("pattern")
        if pattern and pattern not in kws:
            kws.append(pattern)
        for act in sig.get("completed_ml_actions") or []:
            tok = _normalize_ml_token(str(act))
            if tok and tok not in kws:
                kws.append(tok)
        for act in sig.get("failed_skills") or []:
            tok = _normalize_ml_token(str(act))
            if tok and tok not in kws:
                kws.append(tok)
        for reason in sig.get("normalized_failure_reasons") or []:
            if reason and reason not in kws:
                kws.append(reason)
    return kws


def _build_node_from_spec(
    episode_meta: Dict[str, Any],
    spec: Dict[str, Any],
    segment: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    layout = episode_meta.get("layout") or "unknown"
    prefix = _layout_prefix(layout)
    node_id = f"{prefix}_{spec['node_id_suffix']}"

    context: Dict[str, Any] = {}
    for key in CONTEXT_KEYS:
        if key == "layout":
            context["layout"] = layout
        elif key == "agent_pair":
            context["agent_pair"] = episode_meta.get("agent_pair")
        else:
            context[key] = spec["context"].get(key, "unknown")

    keywords = _keywords_from_segment(episode_meta, spec["keywords"], segment)
    code_hint = list(spec["code_hint"])

    if segment:
        sig = segment.get("signals") or {}
        completed = sig.get("completed_ml_actions") or []
        extra_hints = _code_hint_from_completed(completed)
        if extra_hints and segment.get("segment_type") in (
            "reward_segment",
            "coordination_segment",
        ):
            code_hint = _merge_code_hints(code_hint, extra_hints)

    stats = empty_stats(
        support_count=1,
        utility=float(spec.get("utility", 0.5)),
        confidence=float(spec.get("confidence", 0.5)),
    )
    return make_skill_node(
        node_id=node_id,
        context=context,
        keywords=keywords,
        content=spec["content"],
        code_hint=code_hint,
        stats=stats,
    )


_GENERIC_FAILURE_PATTERNS = frozenset(
    {"repeated_invalid_skill_selection", "invalid_skill_selection"}
)


def _episode_has_specific_failure_patterns(compact_segments: List[Dict[str, Any]]) -> bool:
    specific = {
        "counter_pickup_unavailable",
        "pot_state_blocks_put_onion",
        "fill_soup_precondition_failed",
        "productive_wait_for_supply",
        "holding_soup_must_deliver",
    }
    return any(
        (s.get("signals") or {}).get("pattern") in specific
        for s in compact_segments
        if s.get("segment_type") == "failure_segment"
    )


def generate_skill_nodes_from_segments(
    episode_meta: Dict[str, Any],
    compact_segments: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Map candidate segment patterns to case-based skill memory nodes."""
    candidates: List[Dict[str, Any]] = []
    seen_suffixes: Set[str] = set()
    skip_generic_failures = _episode_has_specific_failure_patterns(compact_segments)

    for seg in sorted(compact_segments, key=_segment_priority, reverse=True):
        pattern = (seg.get("signals") or {}).get("pattern")
        if not pattern or pattern not in SKILL_SPECS:
            continue
        if skip_generic_failures and pattern in _GENERIC_FAILURE_PATTERNS:
            continue
        spec = SKILL_SPECS[pattern]
        suffix = spec["node_id_suffix"]
        if suffix in seen_suffixes:
            continue
        seen_suffixes.add(suffix)
        candidates.append(_build_node_from_spec(episode_meta, spec, segment=seg))

    total_reward = episode_meta.get("total_reward") or 0
    has_success = any(
        s.get("segment_type") in ("reward_segment", "coordination_segment")
        and (s.get("signals") or {}).get("reward_delta", 0) > 0
        for s in compact_segments
    )

    if (total_reward and int(total_reward) > 0) and not has_success:
        spec = SKILL_SPECS["delivery_event"]
        if spec["node_id_suffix"] not in seen_suffixes:
            candidates.append(_build_node_from_spec(episode_meta, spec))
            seen_suffixes.add(spec["node_id_suffix"])

    failures = [s for s in compact_segments if s["segment_type"] == "failure_segment"]
    stagnation = [s for s in compact_segments if s["segment_type"] == "stagnation_segment"]

    has_specific_failure = skip_generic_failures
    has_productive_wait = any(
        (s.get("signals") or {}).get("pattern") == "productive_wait_for_supply"
        for s in stagnation
    )

    if failures and not has_specific_failure and "recover_from_wrong_object_replanning" not in seen_suffixes:
        spec = SKILL_SPECS["repeated_invalid_skill_selection"]
        candidates.append(_build_node_from_spec(episode_meta, spec, segment=failures[0]))
        seen_suffixes.add(spec["node_id_suffix"])

    has_counter_wait = any(
        (s.get("signals") or {}).get("pattern") == "counter_pickup_unavailable"
        for s in failures
    )
    if stagnation and not has_productive_wait and "restart_soup_cycle_after_stuck" not in seen_suffixes:
        if has_counter_wait:
            pass  # prefer wait_for_counter_supply + productive_wait from failure-driven relabel
        else:
            seg = stagnation[0]
            pattern = (seg.get("signals") or {}).get("pattern") or "no_progress_window"
            spec = SKILL_SPECS.get(pattern) or SKILL_SPECS["no_progress_window"]
            candidates.append(_build_node_from_spec(episode_meta, spec, segment=seg))
            seen_suffixes.add(spec["node_id_suffix"])

    return candidates[: MAX_NODES_PER_EPISODE * 2]


def _code_hint_has_middle_level(code_hint: List[str]) -> bool:
    blob = " ".join(code_hint).lower().replace("-", "_")
    if any(skill in blob for skill in MIDDLE_LEVEL_SKILLS):
        return True
    if re.search(r"\bwait\s*\(", blob) or re.search(r"\bwait\b", blob):
        return True
    if re.search(r"\b(if|agent:)\b", blob):
        return True
    return False


_CONTEXT_FIELD_ALIASES: Dict[str, Dict[str, str]] = {
    "self_status": {
        "not_holding_onion": "holding_nothing",
        "not_holding_dish": "holding_nothing",
        "not_holding_soup": "holding_nothing",
        "empty_handed": "holding_nothing",
        "idle": "idle_or_unclear",
    },
    "teammate_status": {
        "unknown_or_complementary": "unknown_or_complementary",
        "complementary": "unknown_or_complementary",
    },
    "team_phase": {
        "counter_pickup_unavailable": "awaiting_counter_supply",
        "productive_wait_for_supply": "awaiting_counter_supply",
    },
    "progress_status": {
        "stagnation": "long_no_progress",
        "no_progress": "long_no_progress",
    },
}


def normalize_code_hint(raw: Any) -> List[str]:
    """
    Coerce LLM output into a list of hint lines.

    Handles: string vs list, wait(1), N/A, multiline strings.
    """
    if raw is None:
        return []
    parts: List[str] = []
    if isinstance(raw, str):
        text = raw.strip()
        if not text or text.upper() in ("N/A", "NA", "NONE", "NULL", "UNKNOWN"):
            return []
        if "\n" in text:
            parts = [p.strip() for p in text.splitlines() if p.strip()]
        else:
            parts = [text]
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, str):
                t = item.strip()
                if t and t.upper() not in ("N/A", "NA", "NONE", "NULL"):
                    parts.append(t)
    else:
        return []

    out: List[str] = []
    for p in parts:
        pl = p.lower()
        if pl in ("n/a", "na", "none", "null"):
            continue
        if pl == "wait" or pl.startswith("wait("):
            out.append(p if "(" in p else "wait(1)")
            continue
        out.append(p)
    return out


def _sanitize_code_hint_for_node(
    node_id: str,
    content: str,
    code_hint: List[str],
) -> List[str]:
    """Fix contradictory hints (e.g. avoid pickup_onion nodes suggesting pickup_onion)."""
    nid = (node_id or "").lower()
    c = (content or "").lower()
    hints = list(code_hint or [])
    if "avoid" in nid or ("avoid" in c and "pickup_onion" in c):
        if any("pickup_onion" in str(h).lower() for h in hints):
            return ["wait(1)"]
    return hints


def _infer_code_hint_from_content(content: str) -> List[str]:
    """Last-resort hints when LLM omits valid code_hint."""
    c = (content or "").lower()
    if "avoid" in c and ("pickup_onion" in c or "invalid" in c or "not holding" in c):
        return ["wait(1)"]
    if any(x in c for x in ("wait", "counter", "supply", "teammate to place")):
        return ["wait(1)"]
    if "wrong object" in c or "place_obj" in c:
        return ["place_obj_on_counter", "wait(1)"]
    if "deliver" in c or "soup" in c:
        return ["pickup_dish", "fill_dish_with_soup", "deliver_soup"]
    if "onion" in c and "pot" in c:
        return ["pickup_onion", "put_onion_in_pot"]
    if "onion" in c:
        return ["pickup_onion"]
    return ["wait(1)"]


def normalize_keywords(
    raw: Any,
    episode_meta: Dict[str, Any],
    context: Optional[Dict[str, Any]] = None,
    content: str = "",
) -> List[str]:
    """Ensure non-empty keywords for retrieval (pad from context / episode meta)."""
    kws: List[str] = []
    if isinstance(raw, list):
        kws = [str(k).strip() for k in raw if str(k).strip()]
    elif isinstance(raw, str) and raw.strip():
        kws = [raw.strip()]

    ctx = context or {}
    for key in CONTEXT_KEYS:
        val = ctx.get(key)
        if val and str(val) != "unknown" and str(val) not in kws:
            kws.append(str(val))
    for key in ("layout", "agent_pair"):
        val = episode_meta.get(key) if key == "layout" else episode_meta.get("agent_pair")
        if val and str(val) not in kws:
            kws.append(str(val))

  # tokens from content
    for tok in re.findall(r"[a-z][a-z0-9_]{2,}", (content or "").lower()):
        if tok not in kws and len(kws) < 16:
            kws.append(tok)

    return kws[:16]


def sanitize_context_fields(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Map common LLM typos to allowed coarse context enums."""
    out = dict(ctx or {})
    for field, aliases in _CONTEXT_FIELD_ALIASES.items():
        val = str(out.get(field) or "unknown").strip()
        out[field] = aliases.get(val.lower(), val)
    if not out.get("layout"):
        out["layout"] = "unknown"
    if not out.get("agent_pair"):
        out["agent_pair"] = "unknown-unknown"
    for key in CONTEXT_KEYS:
        if key not in out or not out[key]:
            out[key] = "unknown"
    return out


def prepare_skill_node_for_validation(
    node: Dict[str, Any],
    episode_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Normalize a raw or LLM node dict before validate_and_normalize_nodes."""
    layout = episode_meta.get("layout") or "unknown"
    ctx = sanitize_context_fields(node.get("context") or {})
    if not ctx.get("layout") or ctx.get("layout") == "unknown":
        ctx["layout"] = layout
    if not ctx.get("agent_pair") or ctx.get("agent_pair") == "unknown-unknown":
        ctx["agent_pair"] = episode_meta.get("agent_pair") or "unknown-unknown"

    content = (node.get("content") or "").strip()
    nid = node.get("node_id") or ""
    code_hint = normalize_code_hint(node.get("code_hint"))
    if not code_hint or not _code_hint_has_middle_level(code_hint):
        code_hint = _infer_code_hint_from_content(content)
    code_hint = _sanitize_code_hint_for_node(nid, content, code_hint)

    keywords = normalize_keywords(
        node.get("keywords"),
        episode_meta,
        context=ctx,
        content=content,
    )
    memory_type = normalize_memory_type(node.get("memory_type")) or _infer_memory_type(
        {"node_id": nid, "content": content, "keywords": keywords}
    )

    if not nid:
        slug = re.sub(r"[^a-z0-9]+", "_", content[:40].lower()).strip("_") or "skill"
        prefix = _layout_prefix(layout)
        nid = f"{prefix}_{slug}"

    stats = node.get("stats") if isinstance(node.get("stats"), dict) else empty_stats()
    if memory_type and memory_type not in keywords:
        keywords.append(memory_type)
    return make_skill_node(
        node_id=nid,
        context=ctx,
        keywords=keywords,
        content=content,
        code_hint=code_hint,
        stats=stats,
        memory_type=memory_type,
    )


def validate_and_normalize_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for node in nodes:
        n = {k: v for k, v in node.items() if k not in FORBIDDEN_NODE_KEYS}
        if not n.get("node_id"):
            continue
        content = (n.get("content") or "").strip()
        if not content:
            continue
        code_hint = normalize_code_hint(n.get("code_hint"))
        if not code_hint or not _code_hint_has_middle_level(code_hint):
            code_hint = _infer_code_hint_from_content(content)
        if not code_hint:
            continue
        keywords = normalize_keywords(n.get("keywords"), {}, context=n.get("context") or {}, content=content)
        if not keywords:
            continue
        ctx = sanitize_context_fields(n.get("context") or {})
        if not ctx.get("layout") or not ctx.get("agent_pair"):
            continue
        stats = {k: (n.get("stats") or {}).get(k, STATS_DEFAULT[k]) for k in STATS_DEFAULT}
        stats["support_count"] = max(1, int(stats.get("support_count", 1)))
        stats["utility"] = float(stats["utility"])
        stats["confidence"] = float(min(1.0, max(0.0, stats["confidence"])))
        memory_type = normalize_memory_type(n.get("memory_type")) or _infer_memory_type(n)
        if memory_type and memory_type not in keywords:
            keywords = list(keywords) + [memory_type]
        out.append(
            make_skill_node(
                node_id=n["node_id"],
                context=ctx,
                keywords=keywords,
                content=content,
                code_hint=code_hint,
                stats=stats,
                memory_type=memory_type,
            )
        )
    return out


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _keyword_overlap(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _code_hint_overlap(a: List[str], b: List[str]) -> float:
    sa = {_normalize_text(x) for x in a}
    sb = {_normalize_text(x) for x in b}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def normalize_memory_type(value: Any) -> Optional[str]:
    """Map LLM memory_type to an allowed category, or None."""
    if not value:
        return None
    raw = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "scoring": "scoring_skill",
        "coordination": "coordination_skill",
        "waiting": "waiting_skill",
        "wait": "waiting_skill",
        "transition": "transition_skill",
        "failure_avoidance": "failure_avoidance_skill",
        "failure": "failure_avoidance_skill",
        "recovery": "recovery_skill",
        "recover": "recovery_skill",
    }
    if raw in ALLOWED_MEMORY_TYPES:
        return raw
    if raw in aliases:
        return aliases[raw]
    if raw.endswith("_skill") and raw in ALLOWED_MEMORY_TYPES:
        return raw
    for mt in ALLOWED_MEMORY_TYPES:
        if mt in raw or raw in mt:
            return mt
    return None


def _infer_memory_type(node: Dict[str, Any]) -> Optional[str]:
    """Heuristic fallback when the LLM omits memory_type."""
    blob = _normalize_text(
        " ".join(
            [
                node.get("node_id") or "",
                node.get("content") or "",
                " ".join(node.get("keywords") or []),
            ]
        )
    )
    if any(x in blob for x in ("recover", "stuck", "stagnat", "restart", "replan")):
        return "recovery_skill"
    if any(
        x in blob
        for x in (
            "avoid",
            "invalid",
            "wrong_object",
            "duplicate",
            "blocking",
            "precondition",
            "failure",
        )
    ):
        return "failure_avoidance_skill"
    if any(x in blob for x in ("wait", "productive_wait", "holding_dish", "cooking")):
        if "deliver" not in blob and "fill" not in blob:
            return "waiting_skill"
    if any(
        x in blob
        for x in (
            "teammate",
            "complement",
            "parallel",
            "coordinate",
            "while_teammate",
            "role",
        )
    ):
        return "coordination_skill"
    if any(
        x in blob
        for x in (
            "after_delivery",
            "post_delivery",
            "next_cycle",
            "transition",
            "refill",
            "restart",
        )
    ):
        return "transition_skill"
    if any(x in blob for x in ("deliver", "fill_dish", "ready", "reward", "scoring")):
        return "scoring_skill"
    return None


def _node_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if a.get("node_id") == b.get("node_id"):
        return True

    ma = a.get("memory_type")
    mb = b.get("memory_type")
    if ma and mb and ma != mb:
        return False

    ca, cb = a.get("context") or {}, b.get("context") or {}
    ctx_keys = ("layout", "agent_pair", "team_phase", "progress_status")
    ctx_matches = sum(1 for k in ctx_keys if ca.get(k) == cb.get(k) and ca.get(k) is not None)
    if ctx_matches >= 3:
        if _normalize_text(a.get("content", "")) == _normalize_text(b.get("content", "")):
            return True
        if _keyword_overlap(a.get("keywords") or [], b.get("keywords") or []) >= 0.55:
            return True
        if _code_hint_overlap(a.get("code_hint") or [], b.get("code_hint") or []) >= 0.4:
            return True

    if _normalize_text(a.get("content", "")) == _normalize_text(b.get("content", "")):
        if ctx_matches >= 2:
            return True

    kw_overlap = _keyword_overlap(a.get("keywords") or [], b.get("keywords") or [])
    hint_overlap = _code_hint_overlap(a.get("code_hint") or [], b.get("code_hint") or [])
    if ctx_matches >= 2 and kw_overlap >= 0.5 and hint_overlap >= 0.35:
        return True

    return False


def _merge_stats(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    ts = target.setdefault("stats", empty_stats())
    ss = source.get("stats") or {}
    old_n = int(ts.get("support_count", 1))
    add_n = int(ss.get("support_count", 1))
    new_n = old_n + add_n
    ts["support_count"] = new_n
    ts["utility"] = (float(ts.get("utility", 0.5)) * old_n + float(ss.get("utility", 0.5)) * add_n) / new_n
    ts["confidence"] = min(1.0, max(float(ts.get("confidence", 0.5)), float(ss.get("confidence", 0.5))) + 0.03 * add_n)


def _merge_keywords(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    merged: List[str] = []
    for k in (target.get("keywords") or []) + (source.get("keywords") or []):
        if k not in merged:
            merged.append(k)
    target["keywords"] = merged


def _merge_code_hints_field(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    target["code_hint"] = _merge_code_hints(
        target.get("code_hint") or [],
        source.get("code_hint") or [],
    )


def deduplicate_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for node in nodes:
        found = False
        for existing in merged:
            if _node_similarity(existing, node):
                _merge_stats(existing, node)
                _merge_keywords(existing, node)
                _merge_code_hints_field(existing, node)
                found = True
                break
        if not found:
            merged.append(json.loads(json.dumps(node)))
    return merged[:MAX_NODES_PER_EPISODE]


def _default_output_path(summary_path: str, episode_id: Any) -> str:
    base = os.path.dirname(summary_path)
    eid = int(episode_id) if episode_id is not None else 0
    return os.path.join(base, f"skill_nodes_episode_{eid:03d}.json")


def _guess_raw_trace_path(summary_path: str, episode_id: Any) -> Optional[str]:
    base = os.path.dirname(summary_path)
    eid = int(episode_id) if episode_id is not None else 0
    candidate = os.path.join(base, f"episode_{eid:03d}_raw_trace.jsonl")
    return candidate if os.path.exists(candidate) else None


def extract_skill_nodes_from_episode(
    summary_path: str,
    raw_trace_path: Optional[str] = None,
    output_path: Optional[str] = None,
    *,
    extraction_mode: str = "llm",
    gpt_model: str = "gpt-3.5-turbo",
    api_sleep: float = 1.0,
    api_error_sleep: float = 5.0,
) -> Dict[str, Any]:
    """
    Load episode logs, extract candidate segments, emit 4-8 diverse case-based skill nodes.

    Segment preparation is rule-based; skill node content is produced by the LLM
    when extraction_mode is "llm" (default). Use extraction_mode="rule_based" only
    for ablation / offline replay without API calls.

    Works with episode_summary.json alone; raw_trace.jsonl enriches reward/stagnation detection.
    """
    summary = load_json(summary_path)
    episode_id = summary.get("episode_id")

    if raw_trace_path is None:
        raw_trace_path = _guess_raw_trace_path(summary_path, episode_id)

    raw_trace = load_jsonl(raw_trace_path) if raw_trace_path and os.path.exists(raw_trace_path) else None

    episode_meta = build_episode_meta(summary)
    compact_segments = extract_candidate_segments(summary, raw_trace)

    llm_record: Optional[Dict[str, Any]] = None
    if extraction_mode == "llm":
        from .skill_llm_extractor import generate_skill_nodes_with_llm

        skill_nodes, llm_record = generate_skill_nodes_with_llm(
            episode_meta=episode_meta,
            compact_segments=compact_segments,
            model=gpt_model,
            api_sleep=api_sleep,
            api_error_sleep=api_error_sleep,
        )
        if not skill_nodes:
            rule_nodes = generate_skill_nodes_from_segments(
                episode_meta=episode_meta,
                compact_segments=compact_segments,
            )
            skill_nodes = validate_and_normalize_nodes(
                [prepare_skill_node_for_validation(n, episode_meta) for n in rule_nodes]
            )
            if llm_record is not None:
                llm_record["pipeline_fallback"] = "rule_based_after_empty_llm"
    else:
        skill_nodes = generate_skill_nodes_from_segments(
            episode_meta=episode_meta,
            compact_segments=compact_segments,
        )
        skill_nodes = validate_and_normalize_nodes(
            [prepare_skill_node_for_validation(n, episode_meta) for n in skill_nodes]
        )
    skill_nodes = deduplicate_nodes(skill_nodes)

    result = {
        "episode_id": episode_meta.get("episode_id"),
        "extraction_mode": extraction_mode,
        "metadata": {
            "layout": episode_meta.get("layout"),
            "p0_algo": episode_meta.get("p0_algo"),
            "p1_algo": episode_meta.get("p1_algo"),
            "horizon": episode_meta.get("horizon"),
            "total_reward": episode_meta.get("total_reward"),
        },
        "candidate_segments": compact_segments,
        "skill_nodes": skill_nodes,
        "llm_extraction": llm_record,
    }

    if output_path is None:
        output_path = _default_output_path(summary_path, episode_id)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result
