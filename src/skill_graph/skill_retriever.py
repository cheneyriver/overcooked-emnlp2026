"""Rule-based and graph-aware retrieval of case-based skill memory nodes for Planner injection."""

import json
import os
import random
from typing import Any, Dict, List, Optional, Set, Tuple

from .schemas import CONTEXT_KEYS, MIDDLE_LEVEL_SKILLS
from .skill_environment import (
    augment_context_with_environment,
    match_situational_triggers,
    normalize_failure_reason,
    should_suppress_node,
)

# Fields used for context similarity (agent_pair handled separately).
_CONTEXT_MATCH_KEYS = (
    "team_phase",
    "pot_status",
    "self_status",
    "teammate_status",
    "progress_status",
)

# Node progress_status values that require a matching current progress_status.
_STRICT_PROGRESS_PAIRS = {
    "long_no_progress_after_delivery",
    "low_progress_with_repeated_precondition_failure",
}

# team_phase values required for certain node patterns (by node_id suffix or team_phase).
_TEAM_PHASE_HINTS = {
    "delivery_next_pot": {"delivery_to_next_cycle"},
    "restart_soup_cycle": {
        "low_progress_or_stagnation",
        "post_delivery_restart",
    },
    "recover_from_wrong_object": {
        "role_switch_or_replanning",
        "low_progress_or_stagnation",
    },
    "wait_for_counter": {
        "awaiting_counter_supply",
    },
    "productive_wait": {
        "awaiting_counter_supply",
        "low_progress_or_stagnation",
    },
}


def load_skill_nodes(path_or_paths: Any) -> List[Dict[str, Any]]:
    """
    Load skill nodes from skill_graph.json, a nodes list file, or multiple paths.
    """
    if path_or_paths is None:
        return []
    paths = path_or_paths if isinstance(path_or_paths, (list, tuple)) else [path_or_paths]
    nodes: List[Dict[str, Any]] = []
    seen_ids: Set[str] = set()
    for path in paths:
        if not path or not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        batch = data.get("nodes") if isinstance(data, dict) else data
        if not isinstance(batch, list):
            continue
        for node in batch:
            if not isinstance(node, dict):
                continue
            nid = node.get("node_id")
            if nid and nid in seen_ids:
                continue
            if nid:
                seen_ids.add(nid)
            nodes.append(node)
    return nodes


def _norm_ml(action: Any) -> Optional[str]:
    if action is None:
        return None
    s = str(action).strip().lower().replace("-", "_")
    if s.startswith("wait"):
        return "wait"
    for skill in sorted(MIDDLE_LEVEL_SKILLS, key=len, reverse=True):
        if skill in s:
            return skill
    return None


def _infer_held_status(held_name: Optional[str], is_soup_in_dish: bool = False) -> str:
    if held_name is None or held_name == "nothing":
        return "holding_nothing"
    name = str(held_name).lower()
    if name == "soup" or is_soup_in_dish:
        return "holding_soup"
    if name == "onion":
        return "holding_onion"
    if name == "dish":
        return "holding_dish"
    if name == "tomato":
        return "holding_onion"  # treat as ingredient holder
    return "holding_wrong_object"


def infer_pot_status(state: Any, mdp: Any, pot_id_to_pos: List[Any]) -> str:
    """Infer coarse pot status from MDP pot states."""
    if state is None or mdp is None:
        return "unknown"
    try:
        pot_states = mdp.get_pot_states(state)
    except Exception:
        return "unknown"

    has_empty = bool(pot_states.get("empty"))
    has_ready = bool(pot_states.get("ready"))
    has_cooking = bool(pot_states.get("cooking"))
    n1 = len(pot_states.get("1_items") or [])
    n2 = len(pot_states.get("2_items") or [])
    n3 = len(pot_states.get("3_items") or [])

    # overcooked 0.0.1 nested structure
    if not (n1 or n2 or n3 or has_ready or has_cooking) and "onion" in pot_states:
        onion_pots = pot_states.get("onion") or {}
        if onion_pots.get("ready"):
            has_ready = True
        if onion_pots.get("cooking"):
            has_cooking = True
        partial = onion_pots.get("partially_full") or []
        if partial:
            try:
                pos = partial[0]
                obj = state.get_object(pos)
                _, num_items, _ = obj.state
                if num_items == 1:
                    n1 = 1
                elif num_items == 2:
                    n2 = 1
                elif num_items >= 3:
                    n3 = 1
            except Exception:
                pass

    if has_ready:
        return "ready"
    if has_cooking:
        return "cooking"
    if n3:
        return "full"
    if n2:
        return "has_2_onions"
    if n1:
        return "has_1_onion"
    if has_empty:
        return "empty"
    return "unknown"


def _infer_team_phase(
    pot_status: str,
    self_status: str,
    teammate_status: str,
    recent_info: Optional[Dict[str, Any]],
) -> str:
    recent = recent_info or {}
    recent_completed = recent.get("recent_completed_ml_actions") or []
    recent_failures = int(recent.get("recent_validation_failures") or 0)
    steps_since_reward = recent.get("steps_since_reward")
    teammate_recent = recent.get("teammate_recent_ml") or []

    if recent_failures >= 2 or self_status == "holding_wrong_object":
        return "role_switch_or_replanning"

    if steps_since_reward is not None and steps_since_reward >= 25 and pot_status in (
        "empty",
        "has_1_onion",
        "unknown",
    ):
        return "low_progress_or_stagnation"

    if steps_since_reward is not None and 0 < steps_since_reward <= 15 and pot_status in (
        "empty",
        "has_1_onion",
        "has_2_onions",
        "ready_or_just_emptied",
    ):
        if "deliver_soup" in recent_completed or teammate_status == "holding_soup_or_delivering":
            return "delivery_to_next_cycle"

    if teammate_status == "holding_soup_or_delivering" or "deliver_soup" in teammate_recent:
        return "delivery_to_next_cycle"

    if self_status == "holding_soup" or (
        self_status == "holding_dish" and pot_status in ("ready", "cooking")
    ):
        return "dish_delivery"

    if pot_status == "ready":
        return "dish_delivery"

    if pot_status == "cooking":
        return "pot_cooking"

    if pot_status in ("empty", "has_1_onion", "has_2_onions", "full"):
        if self_status in ("holding_onion", "holding_nothing") or teammate_status == "holding_onion":
            return "onion_collection"

    if steps_since_reward is not None and steps_since_reward <= 5 and pot_status == "empty":
        return "post_delivery_restart"

    return "unknown"


def _infer_progress_status(
    pot_status: str,
    self_status: str,
    teammate_status: str,
    recent_info: Optional[Dict[str, Any]],
) -> str:
    recent = recent_info or {}
    steps_since_reward = recent.get("steps_since_reward")
    recent_failures = int(recent.get("recent_validation_failures") or 0)
    recent_completed = recent.get("recent_completed_ml_actions") or []
    timestep = recent.get("timestep", 0)

    if recent_failures >= 2:
        return "low_progress_with_repeated_precondition_failure"

    if steps_since_reward is not None and steps_since_reward >= 30 and pot_status in (
        "empty",
        "has_1_onion",
    ):
        return "long_no_progress_after_delivery"

    if (
        "deliver_soup" in recent_completed
        or teammate_status == "holding_soup_or_delivering"
        or self_status == "holding_soup"
        or pot_status == "ready"
    ):
        return "reward_or_delivery_nearby"

    if timestep < 20 and pot_status == "empty" and self_status == "holding_nothing":
        return "normal_progress"

    if steps_since_reward is None or steps_since_reward > 40:
        return "normal_progress"

    return "unknown"


def _infer_teammate_status(
    teammate_held: Optional[str],
    teammate_recent_ml: List[str],
) -> str:
    if teammate_held == "soup" or "deliver_soup" in teammate_recent_ml:
        return "holding_soup_or_delivering"
    if teammate_held == "onion":
        return "holding_onion"
    if teammate_held == "dish":
        return "holding_dish"
    if teammate_held == "nothing" or teammate_held is None:
        if teammate_recent_ml:
            last = teammate_recent_ml[-1]
            if last in ("pickup_onion", "put_onion_in_pot"):
                return "unknown_or_complementary"
        return "holding_nothing"
    return "idle_or_unclear"


def build_current_skill_context(
    state: Any,
    agent_id: int,
    layout: str,
    agent_pair: str,
    mdp: Any = None,
    pot_id_to_pos: Optional[List[Any]] = None,
    recent_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build retrieval context from live game state and optional recent logs."""
    teammate_id = 1 - int(agent_id)
    ego = state.players[agent_id]
    teammate = state.players[teammate_id]
    ego_held = ego.held_object.name if ego.held_object else "nothing"
    tm_held = teammate.held_object.name if teammate.held_object else "nothing"
    ego_is_soup = ego_held == "soup"
    tm_is_soup = tm_held == "soup"

    self_status = _infer_held_status(ego_held, ego_is_soup)
    teammate_status = _infer_teammate_status(
        tm_held if not tm_is_soup else "soup",
        list((recent_info or {}).get("teammate_recent_ml") or []),
    )
    pot_status = infer_pot_status(state, mdp, pot_id_to_pos or [])
    team_phase = _infer_team_phase(pot_status, self_status, teammate_status, recent_info)
    progress_status = _infer_progress_status(
        pot_status, self_status, teammate_status, recent_info
    )

    # Map ready + just delivered heuristic
    recent = recent_info or {}
    if (
        pot_status == "empty"
        and (recent.get("steps_since_reward") or 999) <= 8
        and team_phase == "delivery_to_next_cycle"
    ):
        pot_status = "ready_or_just_emptied"

    return {
        "layout": layout,
        "agent_pair": agent_pair,
        "agent_idx": int(agent_id),
        "team_phase": team_phase,
        "pot_status": pot_status,
        "self_status": self_status,
        "teammate_status": teammate_status,
        "progress_status": progress_status,
    }


def build_current_keywords(
    current_context: Dict[str, Any],
    recent_info: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Build keyword list for overlap scoring."""
    recent = recent_info or {}
    kws: List[str] = []
    for key in CONTEXT_KEYS:
        val = current_context.get(key)
        if val and val != "unknown":
            kws.append(str(val))

    for act in recent.get("recent_completed_ml_actions") or []:
        tok = _norm_ml(act)
        if tok and tok not in kws:
            kws.append(tok)

    for act in recent.get("teammate_recent_ml") or []:
        tok = _norm_ml(act)
        if tok and f"teammate_{tok}" not in kws:
            kws.append(f"teammate_{tok}")

    failed = recent.get("last_failed_skill")
    if failed:
        tok = _norm_ml(failed)
        if tok and tok not in kws:
            kws.append(tok)
        reason = recent.get("last_failure_reason")
        if reason and reason not in kws:
            kws.append(str(reason))

    if recent.get("steps_since_reward") is not None:
        ssr = recent["steps_since_reward"]
        if ssr >= 25:
            kws.append("long_no_progress")
        if ssr <= 10 and "deliver_soup" in (recent.get("recent_completed_ml_actions") or []):
            kws.append("delivery_event")

    return kws


def _jaccard(a: List[str], b: List[str]) -> float:
    sa = {x.lower() for x in a if x}
    sb = {x.lower() for x in b if x}
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def _context_field_match(current_val: Any, node_val: Any) -> float:
    if not node_val or node_val == "unknown":
        return 0.5  # weak neutral match
    if not current_val or current_val == "unknown":
        return 0.3
    if current_val == node_val:
        return 1.0
    # Partial pot status families
    compatible = {
        ("ready", "ready_or_just_emptied"),
        ("ready_or_just_emptied", "ready"),
        ("cooking", "cooking_or_full"),
        ("full", "cooking_or_full"),
        ("empty", "empty_or_reset"),
        ("empty", "needs_onions_or_empty"),
    }
    if (current_val, node_val) in compatible or (node_val, current_val) in compatible:
        return 0.6
    return 0.0


def _node_id_hint(node: Dict[str, Any]) -> str:
    nid = (node.get("node_id") or "").lower()
    for hint in _TEAM_PHASE_HINTS:
        if hint.replace("_", "") in nid.replace("_", ""):
            return hint
    return ""


def _node_context_compatible(
    current_context: Dict[str, Any],
    node: Dict[str, Any],
) -> bool:
    """Hard filters to avoid bad injections (e.g. stuck node at game start)."""
    nctx = node.get("context") or {}
    cur_prog = current_context.get("progress_status")
    node_prog = nctx.get("progress_status")

    if node_prog in _STRICT_PROGRESS_PAIRS and cur_prog != node_prog:
        return False

    if node_prog == "long_no_progress_after_delivery":
        if cur_prog not in (
            "long_no_progress_after_delivery",
            "low_progress_with_repeated_precondition_failure",
        ):
            return False

    hint = _node_id_hint(node)
    cur_phase = current_context.get("team_phase")

    if hint == "delivery_next_pot":
        if cur_phase not in (
            "delivery_to_next_cycle",
            "dish_delivery",
            "post_delivery_restart",
        ):
            if cur_prog != "reward_or_delivery_nearby":
                return False

    if hint == "restart_soup_cycle":
        if cur_phase not in (
            "low_progress_or_stagnation",
            "post_delivery_restart",
        ) and cur_prog not in (
            "long_no_progress_after_delivery",
            "low_progress_with_repeated_precondition_failure",
        ):
            return False

    if hint == "recover_from_wrong_object":
        supply = current_context.get("counter_supply") or {}
        if supply.get("no_onion_on_counter") and current_context.get(
            "self_status"
        ) == "holding_nothing":
            return False
        if cur_phase != "role_switch_or_replanning" and cur_prog != (
            "low_progress_with_repeated_precondition_failure"
        ):
            if current_context.get("self_status") != "holding_wrong_object":
                return False

    if hint == "restart_soup_cycle":
        supply = current_context.get("counter_supply") or {}
        if supply.get("no_onion_on_counter") and current_context.get(
            "self_status"
        ) == "holding_nothing":
            if cur_prog not in (
                "long_no_progress_after_delivery",
                "low_progress_with_repeated_precondition_failure",
            ):
                return False

    # Early game: do not inject stagnation restart nodes
    timestep = current_context.get("_timestep")
    if timestep is not None and timestep < 30:
        if "restart" in (node.get("node_id") or "").lower() or "stuck" in (
            node.get("node_id") or ""
        ).lower():
            if cur_prog in ("normal_progress", "unknown"):
                return False

    return True


def score_skill_node(
    current_context: Dict[str, Any],
    current_keywords: List[str],
    node: Dict[str, Any],
) -> float:
    """Rule-based similarity in [0, 1]."""
    nctx = node.get("context") or {}
    if nctx.get("layout") and nctx.get("layout") != current_context.get("layout"):
        return 0.0

    if not _node_context_compatible(current_context, node):
        return 0.0

    # agent_pair: require exact match for stage-1 retrieval
    cap = current_context.get("agent_pair")
    nap = nctx.get("agent_pair")
    if nap and cap and nap != cap:
        return 0.0

    field_scores = [_context_field_match(current_context.get(k), nctx.get(k)) for k in _CONTEXT_MATCH_KEYS]
    context_score = sum(field_scores) / len(field_scores) if field_scores else 0.0

    if nap and cap and nap == cap:
        context_score = min(1.0, context_score * 1.05)

    keyword_score = _jaccard(current_keywords, node.get("keywords") or [])
    return 0.75 * context_score + 0.25 * keyword_score


def rank_skill_nodes(
    current_context: Dict[str, Any],
    current_keywords: List[str],
    skill_nodes: List[Dict[str, Any]],
) -> List[Tuple[Dict[str, Any], float]]:
    """Score all layout-compatible nodes, highest first (score > 0 only)."""
    layout = current_context.get("layout")
    ranked: List[Tuple[Dict[str, Any], float]] = []
    for node in skill_nodes:
        nctx = node.get("context") or {}
        if layout and nctx.get("layout") and nctx.get("layout") != layout:
            continue
        s = score_skill_node(current_context, current_keywords, node)
        if s > 0:
            ranked.append((node, s))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def retrieve_skill_node(
    current_context: Dict[str, Any],
    current_keywords: List[str],
    skill_nodes: List[Dict[str, Any]],
    top_k: int = 1,
    threshold: float = 0.5,
    fallback_best_below_threshold: bool = False,
    recent_info: Optional[Dict[str, Any]] = None,
    trigger_first: bool = True,
) -> Tuple[List[Tuple[Dict[str, Any], float]], str]:
    """
    Return up to top_k (node, score) pairs and a reason tag.

    When trigger_first is True, situational triggers run before similarity ranking.
    If any node meets threshold, return those (reason ``injected``).
    Else if fallback_best_below_threshold and any positive score exists,
    return the best node anyway (reason ``best_below_threshold``) unless suppressed.
    Otherwise return empty list (reason ``below_threshold``).

    Default fallback is False: scores below ``threshold`` do not inject.
    """
    if trigger_first:
        triggered = match_situational_triggers(
            current_context, recent_info, skill_nodes
        )
        if triggered:
            node, score, tag = triggered
            return [(node, score)][:top_k], tag

    ranked = [
        (n, s)
        for n, s in rank_skill_nodes(current_context, current_keywords, skill_nodes)
        if not should_suppress_node(n, current_context)
    ]
    above = [(n, s) for n, s in ranked if s >= threshold]
    if above:
        return above[:top_k], "injected"
    if fallback_best_below_threshold and ranked:
        return ranked[:top_k], "best_below_threshold"
    return [], "below_threshold"


def build_recent_info_from_agent(agent: Any, state: Any) -> Dict[str, Any]:
    """Collect recent episode signals from a ProMediumLevelAgent instance."""
    ts = getattr(state, "timestep", getattr(agent, "current_timestep", 0))
    recent_completed: List[str] = []
    teammate_recent: List[str] = []

    for entry in reversed(getattr(agent, "episode_decision_log", None) or []):
        if entry.get("event") in ("ml_action_completed", "skill_completed"):
            act = (
                entry.get("completed_ml_action")
                or entry.get("completed_skill")
                or entry.get("parsed_ml_action")
            )
            tok = _norm_ml(act)
            if tok and tok not in recent_completed:
                recent_completed.append(tok)
        if len(recent_completed) >= 6:
            break

    tmd = getattr(agent, "teammate_ml_actions_dict", None) or {}
    for key in sorted(tmd.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)[-5:]:
        tok = _norm_ml(tmd[key])
        if tok:
            teammate_recent.append(tok)

    validation_failures = 0
    last_failed = None
    for entry in reversed(getattr(agent, "episode_decision_log", None) or []):
        ev = entry.get("event")
        if ev == "validation_failed":
            validation_failures += 1
            last_failed = entry.get("failed_skill") or last_failed
        if validation_failures >= 3:
            break

    last_delivery_ts = getattr(agent, "_skill_last_delivery_timestep", None)
    steps_since_reward = None
    if last_delivery_ts is not None:
        steps_since_reward = max(0, int(ts) - int(last_delivery_ts))

    raw_reason = getattr(agent, "_skill_last_failure_reason", None)
    return {
        "timestep": int(ts),
        "recent_completed_ml_actions": recent_completed,
        "teammate_recent_ml": teammate_recent,
        "recent_validation_failures": validation_failures,
        "last_failed_skill": last_failed,
        "last_failure_reason": raw_reason,
        "last_failure_reason_normalized": normalize_failure_reason(raw_reason),
        "steps_since_reward": steps_since_reward,
        "layout": getattr(agent, "layout", None),
    }


# ---------------------------------------------------------------------------
# Graph-aware retrieval (edges participate in online Planner injection)
# ---------------------------------------------------------------------------

DEFAULT_RELATION_WEIGHTS: Dict[str, float] = {
    "improves": 0.35,
    "prerequisite": 0.30,
    "co_occurs_with": 0.15,
}

DEFAULT_DIRECTION_WEIGHTS: Dict[str, float] = {
    "prerequisite_incoming": 1.0,
    "prerequisite_outgoing": 0.85,
    "improves_incoming": 1.0,
    "improves_outgoing": 0.5,
    "co_occurs_with": 0.7,
    "seed": 1.0,
}

ROLE_PRIORITY = ("current", "prerequisite", "recovery", "complementary")


def load_skill_graph_from_path(path: Optional[str]) -> Dict[str, Any]:
    """Load full skill graph dict; tolerates missing file and legacy schemas."""
    if not path or not os.path.isfile(path):
        return {"nodes": [], "edges": [], "episodes": []}
    try:
        from .skill_graph_store import load_skill_graph

        graph = load_skill_graph(path)
    except Exception:
        return {"nodes": [], "edges": [], "episodes": []}
    graph.setdefault("nodes", [])
    graph.setdefault("edges", [])
    graph.setdefault("episodes", [])
    domain = graph.get("domain") or {}
    layout = domain.get("layout") or ""
    if layout == "forced_coordination" or "forced_coordination" in (path or ""):
        try:
            from skill_graph.fc_skill_seeds import seed_fc_domain_graph

            graph = seed_fc_domain_graph(graph)
        except Exception:
            pass
    return graph


def build_node_index(nodes: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    index: Dict[str, Dict[str, Any]] = {}
    for node in nodes or []:
        if not isinstance(node, dict):
            continue
        nid = node.get("node_id")
        if nid:
            index[str(nid)] = node
    return index


def _edge_relation(edge: Dict[str, Any]) -> str:
    return str(edge.get("edge_type") or edge.get("relation_type") or "").strip()


def build_edge_adjacency(
    edges: Optional[List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Build outgoing/incoming adjacency lists keyed by node_id."""
    outgoing: Dict[str, List[Dict[str, Any]]] = {}
    incoming: Dict[str, List[Dict[str, Any]]] = {}
    edges_by_id: Dict[str, Dict[str, Any]] = {}

    for edge in edges or []:
        if not isinstance(edge, dict):
            continue
        relation = _edge_relation(edge)
        if relation not in DEFAULT_RELATION_WEIGHTS:
            continue
        source = edge.get("source")
        target = edge.get("target")
        if not source or not target or source == target:
            continue
        source, target = str(source), str(target)
        eid = edge.get("edge_id") or f"edge__{source}__{relation}__{target}"
        normalized = {**edge, "edge_id": eid, "edge_type": relation}
        edges_by_id[eid] = normalized
        outgoing.setdefault(source, []).append(normalized)
        incoming.setdefault(target, []).append(normalized)

    return {
        "outgoing": outgoing,
        "incoming": incoming,
        "edges_by_id": edges_by_id,
        "edge_count": len(edges_by_id),
    }


def is_stuck_or_failure_state(
    current_context: Dict[str, Any],
    recent_info: Optional[Dict[str, Any]] = None,
    current_keywords: Optional[List[str]] = None,
) -> bool:
    recent = recent_info or {}
    kws = {str(k).lower() for k in (current_keywords or [])}
    if int(recent.get("recent_validation_failures") or 0) >= 2:
        return True
    if current_context.get("self_status") == "holding_wrong_object":
        return True
    if current_context.get("team_phase") in (
        "role_switch_or_replanning",
        "low_progress_or_stagnation",
    ):
        return True
    if current_context.get("progress_status") in (
        "low_progress_with_repeated_precondition_failure",
        "long_no_progress_after_delivery",
    ):
        return True
    if "long_no_progress" in kws or "stuck" in kws or "precondition_failure" in kws:
        return True
    return False


def is_failure_like_node(node: Dict[str, Any]) -> bool:
    nid = (node.get("node_id") or "").lower()
    ctx = node.get("context") or {}
    prog = str(ctx.get("progress_status") or "").lower()
    if any(tok in nid for tok in ("stuck", "restart", "failure", "precondition", "recover")):
        return True
    if any(tok in prog for tok in ("low_progress", "long_no_progress", "failure")):
        return True
    if ctx.get("team_phase") == "low_progress_or_stagnation":
        return True
    return False


def code_hints_should_be_conditional(
    node: Dict[str, Any],
    current_context: Dict[str, Any],
) -> bool:
    if should_suppress_node(node, current_context):
        return True
    hints_blob = " ".join(node.get("code_hint") or []).lower()
    self_status = current_context.get("self_status")
    supply = current_context.get("counter_supply") or {}
    if supply.get("no_onion_on_counter") and self_status == "holding_nothing":
        if "pickup_onion" in hints_blob:
            return True
    if supply.get("no_dish_on_counter") and "pickup_dish" in hints_blob:
        return True
    if self_status == "holding_soup" and "pickup_onion" in hints_blob:
        return True
    return False


def _harmful_penalty(node: Dict[str, Any], current_context: Dict[str, Any]) -> float:
    if should_suppress_node(node, current_context):
        return 1.0
    if not _node_context_compatible(current_context, node):
        return 0.8
    return 0.0


def _trigger_bonus_for_node(node: Dict[str, Any], retrieval_reason: str) -> float:
    if retrieval_reason.startswith("trigger_"):
        return 0.15
    return 0.0


def _compute_edge_bonus(
    *,
    edge: Dict[str, Any],
    relation: str,
    direction_key: str,
    state_gate: float,
    relation_weights: Dict[str, float],
    direction_weights: Dict[str, float],
) -> float:
    conf = float(edge.get("confidence", 0.5))
    rw = relation_weights.get(relation, 0.1)
    dw = direction_weights.get(direction_key, 0.5)
    return conf * rw * dw * max(0.0, min(1.0, state_gate))


def _expand_candidates_from_seed(
    seed_node: Dict[str, Any],
    seed_score: float,
    adjacency: Dict[str, Any],
    node_index: Dict[str, Dict[str, Any]],
    current_context: Dict[str, Any],
    current_keywords: List[str],
    recent_info: Optional[Dict[str, Any]],
    *,
    failure_state: bool,
    relation_weights: Dict[str, float],
    direction_weights: Dict[str, float],
) -> List[Dict[str, Any]]:
    seed_id = seed_node.get("node_id")
    if not seed_id:
        return []

    candidates: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def _add(
        node: Dict[str, Any],
        *,
        base_score: float,
        role: str,
        edge: Optional[Dict[str, Any]],
        relation: str,
        direction_key: str,
        why: str,
        state_gate: float = 1.0,
    ) -> None:
        nid = node.get("node_id")
        if not nid or nid in seen:
            return
        if should_suppress_node(node, current_context):
            return
        if not _node_context_compatible(current_context, node):
            return
        seen.add(nid)
        edge_bonus = 0.0
        if edge is not None:
            edge_bonus = _compute_edge_bonus(
                edge=edge,
                relation=relation,
                direction_key=direction_key,
                state_gate=state_gate,
                relation_weights=relation_weights,
                direction_weights=direction_weights,
            )
        context_bonus = score_skill_node(current_context, current_keywords, node) * 0.1
        penalty = _harmful_penalty(node, current_context)
        final_score = base_score + edge_bonus + context_bonus - penalty
        if final_score <= 0:
            return
        candidates.append(
            {
                "node": node,
                "node_id": nid,
                "role": role,
                "base_score": round(base_score, 4),
                "edge_bonus": round(edge_bonus, 4),
                "context_bonus": round(context_bonus, 4),
                "harmful_penalty": round(penalty, 4),
                "final_score": round(final_score, 4),
                "edge_id": edge.get("edge_id") if edge else None,
                "relation_type": relation if edge else "seed",
                "confidence": float(edge.get("confidence", 0)) if edge else None,
                "direction": direction_key,
                "why_selected": why,
                "used_edge": edge,
            }
        )

    _add(
        seed_node,
        base_score=seed_score,
        role="current",
        edge=None,
        relation="seed",
        direction_key="seed",
        why="Primary seed match for the current situation.",
    )

    outgoing = adjacency.get("outgoing") or {}
    incoming = adjacency.get("incoming") or {}

    for edge in incoming.get(seed_id, []):
        relation = _edge_relation(edge)
        other_id = edge.get("source")
        other = node_index.get(other_id) if other_id else None
        if not other:
            continue
        other_base = score_skill_node(current_context, current_keywords, other)
        if relation == "prerequisite":
            _add(
                other,
                base_score=max(other_base, seed_score * 0.5),
                role="prerequisite",
                edge=edge,
                relation=relation,
                direction_key="prerequisite_incoming",
                why=(
                    f"Prerequisite for {seed_id}: complete {other_id} before applying "
                    f"the current matched skill."
                ),
            )
        elif relation == "improves":
            if failure_state or is_failure_like_node(seed_node):
                boost = 0.2 if failure_state else 0.1
                _add(
                    other,
                    base_score=max(other_base, seed_score * 0.6) + boost,
                    role="recovery",
                    edge=edge,
                    relation=relation,
                    direction_key="improves_incoming",
                    why=(
                        f"Recovery skill: {other_id} improves failure/stagnation "
                        f"related to {seed_id}."
                    ),
                    state_gate=1.0 if failure_state else 0.75,
                )
        elif relation == "co_occurs_with":
            gate = score_skill_node(current_context, current_keywords, other)
            if gate < 0.25:
                continue
            _add(
                other,
                base_score=other_base * 0.6,
                role="complementary",
                edge=edge,
                relation=relation,
                direction_key="co_occurs_with",
                why=f"Complementary skill often co-occurs with {seed_id}.",
                state_gate=gate,
            )

    for edge in outgoing.get(seed_id, []):
        relation = _edge_relation(edge)
        other_id = edge.get("target")
        other = node_index.get(other_id) if other_id else None
        if not other:
            continue
        other_base = score_skill_node(current_context, current_keywords, other)
        target_gate = other_base
        if relation == "prerequisite":
            if target_gate < 0.35:
                continue
            _add(
                other,
                base_score=other_base,
                role="complementary",
                edge=edge,
                relation=relation,
                direction_key="prerequisite_outgoing",
                why=f"Next-step skill after {seed_id} when state matches {other_id}.",
                state_gate=target_gate,
            )
        elif relation == "co_occurs_with":
            if target_gate < 0.25:
                continue
            _add(
                other,
                base_score=other_base * 0.5,
                role="complementary",
                edge=edge,
                relation=relation,
                direction_key="co_occurs_with",
                why=f"Low-priority complementary skill linked from {seed_id}.",
                state_gate=target_gate,
            )

    return candidates


def _select_graph_nodes(
    all_candidates: List[Dict[str, Any]],
    *,
    max_nodes: int = 4,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not all_candidates:
        return [], []
    by_role: Dict[str, List[Dict[str, Any]]] = {r: [] for r in ROLE_PRIORITY}
    for c in sorted(all_candidates, key=lambda x: x["final_score"], reverse=True):
        by_role.setdefault(c["role"], []).append(c)
    selected: List[Dict[str, Any]] = []
    used_ids: Set[str] = set()
    filtered: List[Dict[str, Any]] = []
    for role in ROLE_PRIORITY:
        for cand in by_role.get(role, []):
            nid = cand["node_id"]
            if nid in used_ids:
                filtered.append({**cand, "filtered_reason": "duplicate_node_id"})
                continue
            selected.append(cand)
            used_ids.add(nid)
            break
        if len(selected) >= max_nodes:
            break
    if len(selected) < max_nodes:
        remaining = sorted(
            [c for c in all_candidates if c["node_id"] not in used_ids],
            key=lambda x: x["final_score"],
            reverse=True,
        )
        for cand in remaining:
            if len(selected) >= max_nodes:
                filtered.append({**cand, "filtered_reason": "max_nodes_cap"})
                continue
            selected.append(cand)
            used_ids.add(cand["node_id"])
    for cand in all_candidates:
        if cand["node_id"] not in used_ids and cand not in selected:
            filtered.append({**cand, "filtered_reason": "not_selected"})
    selected.sort(
        key=lambda c: (
            ROLE_PRIORITY.index(c["role"]) if c["role"] in ROLE_PRIORITY else 99,
            -c["final_score"],
        )
    )
    return selected[:max_nodes], filtered


def _serialize_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    edge = c.get("used_edge")
    return {
        "node_id": c.get("node_id"),
        "role": c.get("role"),
        "base_score": c.get("base_score"),
        "edge_bonus": c.get("edge_bonus"),
        "context_bonus": c.get("context_bonus"),
        "harmful_penalty": c.get("harmful_penalty"),
        "final_score": c.get("final_score"),
        "relation_type": c.get("relation_type"),
        "confidence": c.get("confidence"),
        "edge_id": c.get("edge_id"),
        "direction": c.get("direction"),
        "why_selected": c.get("why_selected"),
        "filtered_reason": c.get("filtered_reason"),
        "used_edge": (
            {
                "edge_id": edge.get("edge_id"),
                "source": edge.get("source"),
                "target": edge.get("target"),
                "edge_type": _edge_relation(edge),
                "confidence": edge.get("confidence"),
            }
            if edge
            else None
        ),
    }


def retrieve_graph_skills(
    graph: Dict[str, Any],
    current_context: Dict[str, Any],
    current_keywords: List[str],
    *,
    recent_info: Optional[Dict[str, Any]] = None,
    top_k_seed: int = 1,
    max_expanded: int = 4,
    use_edges: bool = True,
    edge_hops: int = 1,
    threshold: float = 0.5,
    trigger_first: bool = True,
    relation_weights: Optional[Dict[str, float]] = None,
    direction_weights: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Seed retrieval -> 1-hop edge expansion -> rerank -> select."""
    rw = dict(DEFAULT_RELATION_WEIGHTS)
    if relation_weights:
        rw.update(relation_weights)
    dw = dict(DEFAULT_DIRECTION_WEIGHTS)
    if direction_weights:
        dw.update(direction_weights)

    nodes = list(graph.get("nodes") or [])
    edges = list(graph.get("edges") or [])
    node_index = build_node_index(nodes)
    hops = max(0, int(edge_hops))

    empty_result: Dict[str, Any] = {
        "graph_aware": False,
        "seed_nodes": [],
        "expanded_nodes": [],
        "selected_nodes": [],
        "used_edges": [],
        "debug": {},
        "reason": "below_threshold",
        "fallback_reason": None,
    }
    if not nodes:
        empty_result["reason"] = "no_nodes"
        return empty_result

    failure_state = is_stuck_or_failure_state(
        current_context, recent_info, current_keywords
    )

    seed_hits: List[Tuple[Dict[str, Any], float]] = []
    retrieval_reason = "below_threshold"
    if trigger_first:
        triggered = match_situational_triggers(current_context, recent_info, nodes)
        if triggered:
            node, score, tag = triggered
            seed_hits = [(node, float(score))]
            retrieval_reason = tag
    if not seed_hits:
        seed_hits, retrieval_reason = retrieve_skill_node(
            current_context,
            current_keywords,
            nodes,
            top_k=max(1, top_k_seed),
            threshold=threshold,
            fallback_best_below_threshold=False,
            recent_info=recent_info,
            trigger_first=False,
        )
    if not seed_hits:
        empty_result["reason"] = retrieval_reason
        empty_result["debug"] = {"failure_state": failure_state}
        return empty_result

    seed_nodes_log = [
        {"node_id": n.get("node_id"), "base_score": round(float(s), 4), "retrieval_reason": retrieval_reason}
        for n, s in seed_hits
    ]

    if not use_edges or not edges or hops < 1:
        best_node, best_score = seed_hits[0]
        selected = [
            {
                "node": best_node,
                "node_id": best_node.get("node_id"),
                "role": "current",
                "base_score": round(float(best_score), 4),
                "edge_bonus": 0.0,
                "context_bonus": 0.0,
                "harmful_penalty": 0.0,
                "final_score": round(float(best_score), 4),
                "edge_id": None,
                "relation_type": "seed",
                "confidence": None,
                "direction": "seed",
                "why_selected": "Node-only seed retrieval (edges disabled or empty).",
                "used_edge": None,
            }
        ]
        fb = "no_edges" if not edges else "use_edges_disabled"
        return {
            "graph_aware": False,
            "seed_nodes": seed_nodes_log,
            "expanded_nodes": [],
            "selected_nodes": [_serialize_candidate(c) for c in selected],
            "selected_node_objects": selected,
            "used_edges": [],
            "debug": {"failure_state": failure_state, "edge_count": len(edges)},
            "reason": retrieval_reason,
            "fallback_reason": fb if not use_edges or not edges else None,
        }

    adjacency = build_edge_adjacency(edges)
    all_candidates: List[Dict[str, Any]] = []
    expanded_debug: List[Dict[str, Any]] = []
    for seed_node, seed_score in seed_hits[: max(1, top_k_seed)]:
        trigger_bonus = _trigger_bonus_for_node(seed_node, retrieval_reason)
        expanded = _expand_candidates_from_seed(
            seed_node,
            float(seed_score) + trigger_bonus,
            adjacency,
            node_index,
            current_context,
            current_keywords,
            recent_info,
            failure_state=failure_state,
            relation_weights=rw,
            direction_weights=dw,
        )
        expanded_debug.extend(_serialize_candidate(c) for c in expanded)
        all_candidates.extend(expanded)

    selected, filtered = _select_graph_nodes(all_candidates, max_nodes=max(1, max_expanded))
    used_edges = []
    for c in selected:
        edge = c.get("used_edge")
        if edge:
            used_edges.append(
                {
                    "edge_id": edge.get("edge_id"),
                    "source": edge.get("source"),
                    "target": edge.get("target"),
                    "relation_type": _edge_relation(edge),
                    "confidence": edge.get("confidence"),
                }
            )

    return {
        "graph_aware": True,
        "seed_nodes": seed_nodes_log,
        "expanded_nodes": expanded_debug,
        "selected_nodes": [_serialize_candidate(c) for c in selected],
        "selected_node_objects": selected,
        "used_edges": used_edges,
        "debug": {
            "failure_state": failure_state,
            "edge_count": adjacency.get("edge_count", 0),
            "candidate_count": len(all_candidates),
            "filtered": [_serialize_candidate(c) for c in filtered[:20]],
        },
        "reason": retrieval_reason if retrieval_reason.startswith("trigger_") else "graph_injected",
        "fallback_reason": None,
    }
