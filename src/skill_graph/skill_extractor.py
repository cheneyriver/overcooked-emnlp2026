"""Extract 1-3 reusable skill nodes per episode from compressed candidate segments."""

import json
import os
import re
from typing import Any, Dict, List, Optional

from .extract_segments import (
    extract_candidate_segments,
    load_json,
    load_jsonl,
)
from .schemas import (
    ALLOWED_NODE_TYPES,
    FORBIDDEN_NODE_KEYS,
    PRIMITIVE_SKILLS,
    STATS_DEFAULT,
    empty_stats,
    make_skill_node,
)

MAX_NODES_PER_EPISODE = 3

# Pattern -> node template (rule-based baseline)
NODE_TEMPLATES = {
    "delivery_and_next_pot_start": {
        "node_id": "score_sync_delivery_with_next_pot_start",
        "node_type": "scoring",
        "team_phase": "delivery_to_next_cycle_transition",
        "pot_state": "ready_or_just_emptied",
        "recent_pattern": "delivery_and_next_pot_start",
        "principle": (
            "When one agent is delivering soup, the other agent should prepare or start "
            "the next pot cycle instead of waiting."
        ),
        "utility": 0.8,
        "confidence": 0.75,
        "success": 1,
    },
    "dish_fill_then_delivery": {
        "node_id": "score_split_dish_delivery_after_pot_cooking",
        "node_type": "scoring",
        "team_phase": "cooking_to_delivery_transition",
        "pot_state": "ready",
        "recent_pattern": "dish_fill_then_delivery",
        "principle": (
            "After the pot finishes cooking, the team should split dish pickup, soup fill, "
            "and delivery without blocking the next ingredient pipeline."
        ),
        "utility": 0.75,
        "confidence": 0.7,
        "success": 1,
    },
    "delivery_event": {
        "node_id": "score_coordinated_delivery_pipeline",
        "node_type": "scoring",
        "team_phase": "delivery_phase",
        "pot_state": "any",
        "recent_pattern": "delivery_event",
        "principle": (
            "Coordinate complementary roles so soup delivery happens while the teammate "
            "maintains forward progress on the next cooking cycle."
        ),
        "utility": 0.65,
        "confidence": 0.65,
        "success": 1,
    },
    "complementary_roles": {
        "node_id": "score_complementary_role_split",
        "node_type": "scoring",
        "team_phase": "parallel_subtask_execution",
        "pot_state": "any",
        "recent_pattern": "complementary_roles",
        "principle": (
            "Assign complementary sub-roles (onion/pot vs dish/delivery) instead of duplicating "
            "the same high-level task when the team is close to scoring."
        ),
        "utility": 0.7,
        "confidence": 0.7,
        "success": 1,
    },
    "repeated_invalid_skill_selection": {
        "node_id": "avoid_repeated_precondition_failure",
        "node_type": "avoid_waste",
        "team_phase": "role_switch_or_replanning",
        "pot_state": "cooking_or_already_full",
        "recent_pattern": "repeated_invalid_skill_selection",
        "recent_failure_type": "precondition_failure",
        "principle": (
            "Do not repeatedly switch to a skill whose preconditions are not satisfied; "
            "first resolve the held-object or pot-state mismatch before choosing the next task."
        ),
        "utility": -0.7,
        "confidence": 0.85,
        "waste": 1,
    },
    "invalid_skill_selection": {
        "node_id": "avoid_invalid_role_switch_while_holding_object",
        "node_type": "avoid_waste",
        "team_phase": "role_switch_or_replanning",
        "pot_state": "any",
        "recent_pattern": "invalid_skill_selection",
        "recent_failure_type": "precondition_failure",
        "principle": (
            "Do not switch to a dish or pot skill while holding the wrong object; "
            "place items or complete the current sub-goal before replanning."
        ),
        "utility": -0.6,
        "confidence": 0.75,
        "waste": 1,
    },
    "long_wait_without_clear_role": {
        "node_id": "avoid_uncoordinated_long_wait",
        "node_type": "avoid_waste",
        "team_phase": "low_progress_or_stagnation",
        "pot_state": "any",
        "recent_pattern": "long_wait_without_clear_role",
        "principle": (
            "Do not keep waiting without a clear team role; when progress stalls, switch to "
            "a complementary task or move to a non-blocking position."
        ),
        "utility": -0.5,
        "confidence": 0.7,
        "waste": 1,
    },
    "frozen_same_ml_action": {
        "node_id": "avoid_stuck_same_high_level_plan",
        "node_type": "avoid_waste",
        "team_phase": "low_progress_or_stagnation",
        "pot_state": "any",
        "recent_pattern": "frozen_same_ml_action",
        "principle": (
            "If the same high-level skill produces no state change for many steps, "
            "replan to unblock movement or hand off to the teammate."
        ),
        "utility": -0.55,
        "confidence": 0.72,
        "waste": 1,
    },
    "both_pickup_onion": {
        "node_id": "avoid_duplicate_onion_collection",
        "node_type": "avoid_waste",
        "team_phase": "ingredient_collection",
        "pot_state": "needs_onions_or_cooking",
        "recent_pattern": "both_pickup_onion",
        "principle": (
            "Avoid both agents collecting onions when the pipeline needs dish pickup or delivery; "
            "split roles across onion prep and dish/soup handling."
        ),
        "utility": -0.55,
        "confidence": 0.68,
        "waste": 1,
    },
    "both_wait": {
        "node_id": "avoid_dual_idle_wait",
        "node_type": "avoid_waste",
        "team_phase": "low_progress_or_stagnation",
        "pot_state": "any",
        "recent_pattern": "both_wait",
        "principle": (
            "Do not let both agents wait without complementary work; one should advance "
            "the cooking or delivery pipeline."
        ),
        "utility": -0.5,
        "confidence": 0.65,
        "waste": 1,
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


def _build_context(episode_meta: Dict[str, Any], template: Dict[str, Any]) -> Dict[str, Any]:
    ctx = {
        "layout": episode_meta.get("layout"),
        "agent_pair": episode_meta.get("agent_pair"),
        "team_phase": template.get("team_phase"),
        "pot_state": template.get("pot_state"),
        "recent_pattern": template.get("recent_pattern"),
    }
    if template.get("recent_failure_type"):
        ctx["recent_failure_type"] = template["recent_failure_type"]
    else:
        ctx["recent_failure_type"] = None
    return {k: v for k, v in ctx.items() if v is not None}


def generate_skill_nodes_from_segments(
    episode_meta: Dict[str, Any],
    compact_segments: List[Dict[str, Any]],
    allowed_node_types: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Rule-based mapping from segment patterns to skill node templates."""
    allowed = set(allowed_node_types or ["scoring", "avoid_waste"])
    candidates: List[Dict[str, Any]] = []

    for seg in sorted(compact_segments, key=_segment_priority, reverse=True):
        pattern = (seg.get("signals") or {}).get("pattern")
        if not pattern or pattern not in NODE_TEMPLATES:
            continue
        tpl = NODE_TEMPLATES[pattern]
        if tpl["node_type"] not in allowed:
            continue

        stats = empty_stats(
            support_count=1,
            success_count=tpl.get("success", 0),
            waste_count=tpl.get("waste", 0),
            utility=tpl.get("utility", 0.0),
            confidence=tpl.get("confidence", 0.5),
        )
        node = make_skill_node(
            node_id=tpl["node_id"],
            node_type=tpl["node_type"],
            context=_build_context(episode_meta, tpl),
            principle=tpl["principle"],
            stats=stats,
        )
        candidates.append(node)

    # Fallback nodes if nothing matched
    total_reward = episode_meta.get("total_reward") or 0
    has_scoring = any(n["node_type"] == "scoring" for n in candidates)
    has_avoid = any(n["node_type"] == "avoid_waste" for n in candidates)

    if total_reward and int(total_reward) > 0 and not has_scoring:
        tpl = NODE_TEMPLATES["delivery_event"]
        candidates.append(
            make_skill_node(
                node_id=tpl["node_id"],
                node_type="scoring",
                context=_build_context(episode_meta, tpl),
                principle=tpl["principle"],
                stats=empty_stats(success_count=1, utility=0.6, confidence=0.6),
            )
        )

    failures = [s for s in compact_segments if s["segment_type"] == "failure_segment"]
    stagnation = [s for s in compact_segments if s["segment_type"] == "stagnation_segment"]
    if (failures or stagnation) and not has_avoid:
        tpl = NODE_TEMPLATES["repeated_invalid_skill_selection"] if failures else NODE_TEMPLATES["long_wait_without_clear_role"]
        candidates.append(
            make_skill_node(
                node_id=tpl["node_id"],
                node_type="avoid_waste",
                context=_build_context(episode_meta, tpl),
                principle=tpl["principle"],
                stats=empty_stats(waste_count=1, utility=tpl["utility"], confidence=tpl["confidence"]),
            )
        )

    return candidates[: MAX_NODES_PER_EPISODE * 2]


def _is_primitive_node(node: Dict[str, Any]) -> bool:
    nid = (node.get("node_id") or "").lower()
    princ = (node.get("principle") or "").lower()
    for p in PRIMITIVE_SKILLS:
        if p in nid or p.replace("_", " ") in princ:
            if princ.count(p) > 0 and len(princ.split()) < 12:
                return True
    if re.match(r"^(pickup|put|fill|deliver|place|wait)", nid):
        return True
    return False


def validate_and_normalize_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for node in nodes:
        n = {k: v for k, v in node.items() if k not in FORBIDDEN_NODE_KEYS}
        if n.get("node_type") not in ALLOWED_NODE_TYPES:
            continue
        if not n.get("node_id") or not n.get("principle"):
            continue
        if _is_primitive_node(n):
            continue
        stats = n.get("stats") or {}
        for key in ("support_count", "success_count", "waste_count", "utility", "confidence"):
            stats.setdefault(key, STATS_DEFAULT.get(key, 0))
        n["stats"] = stats
        n["context"] = n.get("context") or {}
        out.append(n)
    return out


def _node_similarity(a: Dict[str, Any], b: Dict[str, Any]) -> bool:
    if a.get("node_type") != b.get("node_type"):
        return False
    ca, cb = a.get("context") or {}, b.get("context") or {}
    keys = ("layout", "agent_pair", "team_phase", "recent_pattern")
    matches = sum(1 for k in keys if ca.get(k) == cb.get(k) and ca.get(k) is not None)
    if matches >= 3:
        return True
    if a.get("node_id") == b.get("node_id"):
        return True
    pa = (a.get("principle") or "").strip().lower()
    pb = (b.get("principle") or "").strip().lower()
    if pa and pa == pb:
        return True
    return False


def _merge_stats(target: Dict[str, Any], source: Dict[str, Any], node_type: str) -> None:
    ts = target.setdefault("stats", empty_stats())
    ss = source.get("stats") or {}
    ts["support_count"] = int(ts.get("support_count", 0)) + int(ss.get("support_count", 1))
    ts["success_count"] = int(ts.get("success_count", 0)) + int(ss.get("success_count", 0))
    ts["waste_count"] = int(ts.get("waste_count", 0)) + int(ss.get("waste_count", 0))
    if node_type == "scoring":
        ts["success_count"] = max(ts["success_count"], 1)
        ts["utility"] = min(1.0, float(ts.get("utility", 0)) + 0.05)
    else:
        ts["waste_count"] = max(ts["waste_count"], 1)
        ts["utility"] = max(-1.0, float(ts.get("utility", 0)) - 0.05)
    ts["confidence"] = min(1.0, float(ts.get("confidence", 0.5)) + 0.05)


def deduplicate_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for node in nodes:
        found = False
        for i, existing in enumerate(merged):
            if _node_similarity(existing, node):
                _merge_stats(existing, node, node["node_type"])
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
) -> Dict[str, Any]:
    """
    Load episode logs, extract candidate segments, emit 1-3 skill nodes.

    Works with episode_summary.json alone; raw_trace.jsonl enriches reward/stagnation detection.
    """
    summary = load_json(summary_path)
    episode_id = summary.get("episode_id")

    if raw_trace_path is None:
        raw_trace_path = _guess_raw_trace_path(summary_path, episode_id)

    raw_trace = load_jsonl(raw_trace_path) if raw_trace_path and os.path.exists(raw_trace_path) else None

    episode_meta = build_episode_meta(summary)
    compact_segments = extract_candidate_segments(summary, raw_trace)

    skill_nodes = generate_skill_nodes_from_segments(
        episode_meta=episode_meta,
        compact_segments=compact_segments,
    )
    skill_nodes = validate_and_normalize_nodes(skill_nodes)
    skill_nodes = deduplicate_nodes(skill_nodes)

    result = {
        "episode_id": episode_meta.get("episode_id"),
        "metadata": {
            "layout": episode_meta.get("layout"),
            "p0_algo": episode_meta.get("p0_algo"),
            "p1_algo": episode_meta.get("p1_algo"),
            "horizon": episode_meta.get("horizon"),
            "total_reward": episode_meta.get("total_reward"),
        },
        "candidate_segments": compact_segments,
        "skill_nodes": skill_nodes,
    }

    if output_path is None:
        output_path = _default_output_path(summary_path, episode_id)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    return result
