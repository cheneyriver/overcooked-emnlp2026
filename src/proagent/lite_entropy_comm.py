"""Minimal entropy-driven adaptive communication for lite dual-ProAgent runs."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

_LONG_NO_PROGRESS = frozenset({
    "long_no_progress",
    "low_progress_with_repeated_precondition_failure",
    "long_no_progress_after_delivery",
})


@dataclass
class EntropyInfo:
    h_skill: float
    h_graph: float
    h_coop: float
    h_comm: float
    mode: str
    reason: str
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CommMessage:
    player_id: int
    mode: str
    message: str
    intent: Optional[str]
    target: Optional[str]
    entropy: Dict[str, Any]
    adopted_partner_message: bool = False
    adoption_reason: str = ""


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, value))


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or f < 0:
        return None
    return f


def _node_score(node: Dict[str, Any]) -> Optional[float]:
    for key in ("final_score", "score", "retrieval_score", "base_score"):
        val = _safe_float(node.get(key))
        if val is not None:
            return val
    return None


def _unique_node_scores_from_lists(
    node_lists: List[List[Any]],
) -> List[float]:
    """Keep one score per node_id (max), sorted descending."""
    best_by_id: Dict[str, float] = {}
    for nodes in node_lists:
        if not isinstance(nodes, list):
            continue
        for node in nodes:
            if not isinstance(node, dict):
                continue
            val = _node_score(node)
            if val is None:
                continue
            node_id = node.get("node_id")
            key = str(node_id) if node_id else f"__score__{val:.8f}"
            prev = best_by_id.get(key)
            if prev is None or val > prev:
                best_by_id[key] = val
    return sorted(best_by_id.values(), reverse=True)


def extract_candidate_scores(
    skill_retrieval_log: Optional[Dict[str, Any]],
) -> List[float]:
    if not skill_retrieval_log:
        return []
    log = skill_retrieval_log

    reranked = log.get("reranked_nodes")
    if isinstance(reranked, list) and reranked:
        scores = _unique_node_scores_from_lists([reranked])
        if scores:
            return scores

    return _unique_node_scores_from_lists(
        [
            log.get("selected_nodes") or [],
            log.get("expanded_nodes") or [],
            log.get("seed_nodes") or [],
        ]
    )


def _shannon_entropy_normalized(probs: List[float]) -> float:
    if len(probs) <= 1:
        return 0.0
    h = -sum(p * math.log(p + 1e-12) for p in probs if p > 0)
    return _clamp(h / math.log(len(probs)))


def normalized_entropy_from_scores(scores: List[float]) -> float:
    """
    Normalized Shannon entropy over a tempered softmax of retrieval scores.

    Raw scores live in ~[0, 1] with small gaps; plain exp(score) yields nearly
    uniform probabilities and H_skill≈1. We scale temperature from the top-1
    vs top-2 margin and blend with a margin-based uncertainty term.
    """
    cleaned: List[float] = []
    for raw in scores:
        val = _safe_float(raw)
        if val is not None:
            cleaned.append(val)
    if not cleaned:
        return 1.0

    # Exact duplicate scores without node ids still count as one candidate.
    unique_sorted = sorted(set(cleaned), reverse=True)
    if len(unique_sorted) == 1:
        return 0.0

    top1 = unique_sorted[0]
    top2 = unique_sorted[1]
    spread = top1 - unique_sorted[-1]
    gap12 = top1 - top2
    if spread < 1e-6 or gap12 < 1e-6:
        return 1.0

    # Sharpen softmax using winner margin (retrieval confidence signal).
    temperature = max(gap12 / 2.0, spread / (2.0 * len(unique_sorted)), 0.025)
    exps = [math.exp((s - top1) / temperature) for s in unique_sorted]
    total = sum(exps)
    if total <= 0:
        return 1.0
    probs = [e / total for e in exps]
    shannon_h = _shannon_entropy_normalized(probs)
    margin_h = _clamp(1.0 - gap12 / max(top1, 1e-6))
    return _clamp(0.5 * shannon_h + 0.5 * margin_h)


def compute_graph_uncertainty(
    skill_retrieval_log: Optional[Dict[str, Any]],
) -> Tuple[float, Dict[str, Any]]:
    log = skill_retrieval_log or {}
    seed_nodes = log.get("seed_nodes") or []
    selected_nodes = log.get("selected_nodes") or []
    expanded_nodes = log.get("expanded_nodes") or []
    edges = log.get("used_edges") or log.get("selected_edges") or log.get("edges_used") or []
    scores = extract_candidate_scores(log)
    top_score = max(scores) if scores else 0.0

    has_injection = bool(log.get("injected"))
    has_seed = len(seed_nodes) > 0
    has_selected_nodes = len(selected_nodes) > 0
    has_edges = len(edges) > 0
    has_expanded = len(expanded_nodes) > len(seed_nodes)

    coverage = 0.0
    coverage += 0.25 if has_injection else 0.0
    coverage += 0.20 if has_seed else 0.0
    coverage += 0.20 if has_selected_nodes else 0.0
    coverage += 0.15 if has_edges else 0.0
    coverage += 0.10 if has_expanded else 0.0
    coverage += 0.10 * _clamp(top_score, 0.0, 1.0)

    coverage = _clamp(coverage)
    debug = {
        "has_injection": has_injection,
        "has_seed": has_seed,
        "has_selected_nodes": has_selected_nodes,
        "has_edges": has_edges,
        "has_expanded": has_expanded,
        "top_score": top_score,
        "graph_coverage_score": coverage,
    }
    return 1.0 - coverage, debug


def compute_coop_uncertainty(
    current_context: Dict[str, Any],
    partner_plan: Optional[Dict[str, Any]] = None,
    partner_comm: Optional[Dict[str, Any]] = None,
) -> Tuple[float, List[str]]:
    self_status = current_context.get("self_status")
    teammate_status = current_context.get("teammate_status")
    pot_status = current_context.get("pot_status")
    progress_status = current_context.get("progress_status")
    layout = current_context.get("layout") or ""

    score = 0.0
    triggered: List[str] = []

    def _add(amount: float, rule: str) -> None:
        nonlocal score
        score += amount
        triggered.append(rule)

    if (
        self_status == teammate_status
        and self_status not in ("unknown", "holding_nothing", None)
    ):
        _add(0.15, "same_non_idle_status")

    if self_status == "holding_dish" and teammate_status == "holding_dish":
        _add(0.35, "both_holding_dish")

    if pot_status in ("ready", "ready_or_just_emptied") and self_status == "holding_dish":
        _add(0.15, "pot_ready_self_dish")

    if pot_status in ("ready", "ready_or_just_emptied") and teammate_status == "holding_dish":
        _add(0.15, "pot_ready_teammate_dish")

    if progress_status in _LONG_NO_PROGRESS:
        _add(0.20, "long_no_progress")

    if partner_plan is None or not partner_plan:
        _add(0.10, "no_partner_plan")

    if partner_comm and partner_comm.get("mode") == "coordination_request":
        _add(0.10, "partner_coordination_request")

    if layout == "cramped_room":
        if (
            self_status == "holding_dish"
            and teammate_status == "holding_dish"
            and pot_status in ("ready", "cooking", "ready_or_just_emptied")
        ):
            _add(0.25, "cramped_room_dual_dish_pot_active")

    if layout == "coordination_ring":
        counter_onion = current_context.get("counter_has_onion") is True
        counter_dish = current_context.get("counter_has_dish") is True
        if counter_onion and self_status == "holding_nothing":
            _add(0.12, "counter_onion_available")
        if counter_dish and self_status == "holding_nothing" and pot_status in (
            "ready",
            "ready_or_just_emptied",
            "cooking",
        ):
            _add(0.15, "counter_dish_available")
        if (counter_onion or counter_dish) and self_status == "holding_nothing":
            if teammate_status == "holding_nothing":
                _add(0.10, "counter_relay_unclaimed")
            elif counter_onion and teammate_status == "holding_onion":
                _add(0.08, "counter_onion_while_teammate_holds_onion")

    return _clamp(score), triggered


def detect_critical_conflict(
    current_context: Dict[str, Any],
    partner_plan: Optional[Dict[str, Any]] = None,
    partner_comm: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, List[str]]:
    self_status = current_context.get("self_status")
    teammate_status = current_context.get("teammate_status")
    pot_status = current_context.get("pot_status")
    progress_status = current_context.get("progress_status")

    critical_rules: List[str] = []

    if self_status == "holding_dish" and teammate_status == "holding_dish":
        critical_rules.append("both_holding_dish")

    if pot_status in ("ready", "ready_or_just_emptied") and (
        self_status == "holding_dish" or teammate_status == "holding_dish"
    ):
        critical_rules.append("ready_soup_delivery_conflict")

    if progress_status in _LONG_NO_PROGRESS:
        critical_rules.append("long_no_progress")

    if partner_comm and partner_comm.get("mode") == "coordination_request":
        critical_rules.append("partner_requests_coordination")

    return len(critical_rules) > 0, critical_rules


def aggregate_comm_entropy(
    h_skill: float,
    h_graph: float,
    h_coop: float,
    ws: float = 0.45,
    wg: float = 0.25,
    wc: float = 0.30,
) -> float:
    return _clamp(ws * h_skill + wg * h_graph + wc * h_coop)


def choose_comm_mode(
    h_comm: float,
    low_threshold: float = 0.35,
    high_threshold: float = 0.65,
) -> str:
    """Entropy-threshold mode before policy overrides."""
    if h_comm < low_threshold:
        return "minimal"
    if h_comm < high_threshold:
        return "intent_broadcast"
    return "coordination_request"


def choose_comm_mode_with_policy(
    h_comm: float,
    h_coop: float,
    *,
    low_threshold: float = 0.35,
    high_threshold: float = 0.65,
    coop_gate: float = 0.45,
    cold_start_coop_gate: float = 0.65,
    skill_retrieval_reason: Optional[str] = None,
    critical_conflict: bool = False,
    cold_start_intent: bool = True,
    high_mode_requires_coop: bool = True,
) -> Tuple[str, str, Dict[str, Any]]:
    original_mode = choose_comm_mode(h_comm, low_threshold, high_threshold)
    policy_debug: Dict[str, Any] = {
        "original_mode": original_mode,
        "cold_start_override": False,
        "critical_conflict": critical_conflict,
    }

    if cold_start_intent and skill_retrieval_reason == "skill_graph_not_found_yet":
        if h_coop >= cold_start_coop_gate or critical_conflict:
            return (
                "coordination_request",
                "cold_start_critical_conflict",
                {
                    **policy_debug,
                    "cold_start_override": True,
                    "final_mode": "coordination_request",
                    "mode_policy_reason": "cold_start_critical_conflict",
                },
            )
        return (
            "intent_broadcast",
            "cold_start_default_intent",
            {
                **policy_debug,
                "cold_start_override": True,
                "final_mode": "intent_broadcast",
                "mode_policy_reason": "skill_graph_not_found_yet_without_critical_conflict",
            },
        )

    if h_comm < low_threshold:
        return "minimal", "low_comm_entropy", {**policy_debug, "final_mode": "minimal"}

    if h_comm < high_threshold:
        return (
            "intent_broadcast",
            "medium_comm_entropy",
            {**policy_debug, "final_mode": "intent_broadcast"},
        )

    if high_mode_requires_coop and (h_coop >= coop_gate or critical_conflict):
        return (
            "coordination_request",
            "high_entropy_with_coop_conflict",
            {**policy_debug, "final_mode": "coordination_request"},
        )

    return (
        "intent_broadcast",
        "high_entropy_but_no_coop_conflict",
        {**policy_debug, "final_mode": "intent_broadcast"},
    )


def collect_skill_identifiers(
    skill_retrieval_log: Optional[Dict[str, Any]],
) -> Tuple[set, List[str]]:
    identifiers: set = set()
    if not skill_retrieval_log:
        return identifiers, []

    for key in ("reranked_nodes", "selected_nodes", "expanded_nodes", "seed_nodes"):
        nodes = skill_retrieval_log.get(key) or []
        if not isinstance(nodes, list):
            continue
        for node in nodes:
            if not isinstance(node, dict):
                continue
            nid = node.get("node_id")
            if nid:
                identifiers.add(str(nid).lower())
            for kw in node.get("keywords") or []:
                if kw:
                    identifiers.add(str(kw).lower())
            for tag in node.get("risk_tags") or []:
                if tag:
                    identifiers.add(str(tag).lower())
            content = (node.get("content") or "").lower()
            if content:
                identifiers.add(content)
            node_obj = node.get("node")
            if isinstance(node_obj, dict):
                for sub_key in ("node_id", "content"):
                    val = node_obj.get(sub_key)
                    if val:
                        identifiers.add(str(val).lower())

    used = sorted(
        {
            x
            for x in identifiers
            if any(
                tok in x
                for tok in (
                    "counter_relay",
                    "middle_counter",
                    "handoff",
                    "delivery",
                    "next_pot",
                    "parallel",
                    "onion_restart",
                    "double_dish",
                    "blocking",
                )
            )
        }
    )[:12]
    return identifiers, used


_COMM_TEMPLATE_STRUCTURE: Dict[str, Dict[str, str]] = {
    "coordination_ring_counter_relay_intent": {
        "intent": "middle_counter_relay",
        "role_self": "relay_or_stage_item",
        "role_partner": "receive_or_use_item",
        "target_location": "middle_counter",
    },
    "coordination_ring_cold_start_intent": {
        "intent": "middle_counter_relay",
        "role_self": "relay_or_stage_item",
        "role_partner": "receive_or_use_item",
        "target_location": "middle_counter",
    },
    "coordination_ring_default_intent": {
        "intent": "middle_counter_relay",
        "role_self": "relay_or_stage_item",
        "role_partner": "receive_or_use_item",
        "target_location": "middle_counter",
    },
    "coordination_ring_stage_counter_intent": {
        "intent": "middle_counter_relay",
        "role_self": "relay_or_stage_item",
        "role_partner": "receive_or_use_item",
        "target_location": "middle_counter",
    },
    "coordination_ring_counter_relay_urgent": {
        "intent": "middle_counter_relay",
        "role_self": "relay_or_stage_item",
        "role_partner": "receive_or_use_item",
        "target_location": "middle_counter",
    },
    "coordination_ring_parallel_delivery_intent": {
        "intent": "delivery_next_pot_split",
        "role_self": "delivery_or_next_pot",
        "role_partner": "complementary_delivery_or_refill",
        "target_object": "soup_or_onion",
    },
    "coordination_ring_onion_restart_intent": {
        "intent": "delivery_next_pot_split",
        "role_self": "refill_or_restart_onions",
        "role_partner": "delivery_or_next_pot",
        "target_object": "onion",
    },
    "coordination_ring_dual_dish_urgent": {
        "intent": "avoid_duplicate_delivery",
        "role_self": "deliver_or_yield",
        "role_partner": "complementary_refill_or_clear_path",
        "target_object": "dish_or_soup",
    },
    "coordination_ring_ready_soup_urgent": {
        "intent": "delivery_next_pot_split",
        "role_self": "delivery_or_fill",
        "role_partner": "complementary_delivery_or_refill",
        "target_object": "soup",
    },
    "coordination_ring_split_roles_urgent": {
        "intent": "delivery_next_pot_split",
        "role_self": "delivery_or_next_pot",
        "role_partner": "complementary_delivery_or_refill",
        "target_object": "soup_or_onion",
    },
    "coordination_ring_pickup_counter_onion": {
        "intent": "middle_counter_relay",
        "role_self": "pickup_from_middle_counter",
        "role_partner": "continue_pot_or_relay",
        "target_object": "onion",
        "target_location": "middle_counter",
    },
    "coordination_ring_pickup_counter_dish": {
        "intent": "middle_counter_relay",
        "role_self": "pickup_from_middle_counter",
        "role_partner": "complementary_pot_or_delivery",
        "target_object": "dish",
        "target_location": "middle_counter",
    },
    "coordination_ring_stage_onion_on_counter": {
        "intent": "middle_counter_relay",
        "role_self": "stage_on_middle_counter",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "onion",
        "target_location": "middle_counter",
    },
    "coordination_ring_stage_dish_on_counter": {
        "intent": "middle_counter_relay",
        "role_self": "stage_on_middle_counter",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "dish",
        "target_location": "middle_counter",
    },
    "coordination_ring_partner_pickup_counter_onion": {
        "intent": "middle_counter_relay",
        "role_self": "continue_pot_or_relay",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "onion",
        "target_location": "middle_counter",
    },
    "coordination_ring_counter_onion_waiting_urgent": {
        "intent": "middle_counter_relay",
        "role_self": "pickup_from_middle_counter",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "onion",
        "target_location": "middle_counter",
    },
    "coordination_ring_counter_dish_waiting_urgent": {
        "intent": "middle_counter_relay",
        "role_self": "pickup_from_middle_counter",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "dish",
        "target_location": "middle_counter",
    },
    "coordination_ring_relay_onion_pipeline": {
        "intent": "middle_counter_relay",
        "role_self": "fetch_and_stage_onion",
        "role_partner": "pickup_from_middle_counter",
        "target_object": "onion",
        "target_location": "middle_counter",
    },
    "coord_ready_soup_urgent": {
        "intent": "serve_ready_soup",
        "role_self": "score_ready_soup",
        "role_partner": "complementary_refill_or_clear",
        "target_object": "soup",
    },
    "coord_ready_soup_pickup_dish": {
        "intent": "serve_ready_soup",
        "role_self": "pickup_dish_fill_deliver",
        "role_partner": "refill_or_stage",
        "target_object": "soup",
    },
    "coord_ready_soup_fill_now": {
        "intent": "serve_ready_soup",
        "role_self": "fill_dish_with_soup",
        "role_partner": "refill_or_deliver",
        "target_object": "soup",
    },
    "coord_ready_soup_deliver_now": {
        "intent": "serve_ready_soup",
        "role_self": "deliver_soup",
        "role_partner": "refill_or_pickup_dish",
        "target_object": "soup",
    },
    "cramped_room_dual_dish_urgent": {
        "intent": "avoid_duplicate_delivery",
        "role_self": "deliver_or_yield",
        "role_partner": "complementary_refill_or_clear_path",
        "target_object": "dish_or_soup",
    },
    "cramped_room_wait_dish_intent": {
        "intent": "avoid_duplicate_delivery",
        "role_self": "wait_without_blocking",
        "role_partner": "complementary_refill_or_clear_path",
        "target_object": "dish",
    },
    "cramped_room_onion_pipeline_intent": {
        "intent": "delivery_next_pot_split",
        "role_self": "refill_or_restart_onions",
        "role_partner": "delivery_or_next_pot",
        "target_object": "onion",
    },
    "cramped_room_complementary_intent": {
        "intent": "complementary_role",
        "role_self": "complementary_role",
        "role_partner": "complementary_role",
    },
    "cramped_room_ready_soup_urgent": {
        "intent": "delivery_next_pot_split",
        "role_self": "delivery_or_fill",
        "role_partner": "complementary_refill_or_clear_path",
        "target_object": "soup",
    },
    "cramped_room_split_roles_urgent": {
        "intent": "avoid_duplicate_delivery",
        "role_self": "deliver_or_yield",
        "role_partner": "complementary_refill_or_clear_path",
        "target_object": "dish_or_soup",
    },
}


def _structured_fields_from_source(
    *,
    template_id: Optional[str] = None,
    generic_reason: Optional[str] = None,
    top_skill: Optional[str] = None,
    selected_mla: Optional[str] = None,
) -> Dict[str, Any]:
    """Build structured intent fields for outgoing comm."""
    tid = template_id or generic_reason or ""
    fields: Dict[str, Any] = {
        "intent": top_skill or selected_mla or "continue_current_plan",
        "role_self": None,
        "role_partner": None,
        "target_object": None,
        "target_location": None,
        "message_source": "generic",
        "message_template": tid,
    }
    if template_id and template_id in _COMM_TEMPLATE_STRUCTURE:
        fields.update(_COMM_TEMPLATE_STRUCTURE[template_id])
        fields["message_source"] = "layout_template"
        fields["message_template"] = template_id
        return fields
    if generic_reason == "intent_selected_mla" and selected_mla:
        fields["intent"] = f"execute_{selected_mla}"
        fields["message_source"] = "generic_mla"
    elif generic_reason == "minimal_continue_mla" and selected_mla:
        fields["intent"] = f"continue_{selected_mla}"
        fields["message_source"] = "generic_mla"
    elif generic_reason in _COMM_TEMPLATE_STRUCTURE:
        fields.update(_COMM_TEMPLATE_STRUCTURE[generic_reason])
        fields["message_source"] = "generic_template"
        fields["message_template"] = generic_reason
    return fields


def _is_generic_or_empty_pre_message(message: str) -> bool:
    msg = (message or "").strip()
    if not msg:
        return True
    if msg == "Continuing current subtask.":
        return True
    if msg == "I will keep my current role and avoid duplicating your subtask.":
        return True
    if "continue current" in msg.lower():
        return True
    return False


def preserve_strategy_message_and_attach_mla(
    pre_comm: Dict[str, Any],
    selected_mla: Optional[str],
    current_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Keep pre-planner strategy message; attach post-planner MLA without overwriting."""
    post = dict(pre_comm or {})
    pre_message = (pre_comm or {}).get("message") or ""

    if _is_generic_or_empty_pre_message(pre_message) and selected_mla:
        post["message"] = f"I intend to {selected_mla}."
        post["message_preserved_after_planner"] = False
        post["message_overwrite_reason"] = "pre_message_empty_or_generic"
    else:
        post["message"] = pre_message
        post["message_preserved_after_planner"] = True

    if selected_mla:
        post["selected_mla"] = selected_mla
        post["post_planner_selected_mla"] = selected_mla
        post["selected_mla_attached"] = selected_mla

    return post


def _has_skill_keyword(identifiers: set, key: str) -> bool:
    key_l = key.lower().replace("-", "_")
    if key_l in identifiers:
        return True
    blob = " ".join(identifiers)
    return key_l in blob or key_l.replace("_", " ") in blob


def enrich_context_with_counter_supply(
    current_context: Dict[str, Any],
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> Dict[str, Any]:
    """Attach shared middle-counter supply flags for layout-aware comm."""
    ctx = dict(current_context or {})
    if counter_has_onion is not None:
        ctx["counter_has_onion"] = bool(counter_has_onion)
    if counter_has_dish is not None:
        ctx["counter_has_dish"] = bool(counter_has_dish)
    return ctx


def enrich_context_with_pot_counts(
    current_context: Dict[str, Any],
    *,
    num_ready: Optional[int] = None,
    num_cooking: Optional[int] = None,
    num_partial: Optional[int] = None,
    num_empty: Optional[int] = None,
    num_pots: Optional[int] = None,
) -> Dict[str, Any]:
    """Attach multi-pot counts so comm can react when soup is ready but idle."""
    ctx = dict(current_context or {})
    if num_ready is not None:
        ctx["num_ready"] = int(num_ready)
        if int(num_ready) >= 1 and ctx.get("pot_status") not in (
            "ready",
            "ready_or_just_emptied",
        ):
            ctx["pot_status"] = "ready"
    if num_cooking is not None:
        ctx["num_cooking"] = int(num_cooking)
    if num_partial is not None:
        ctx["num_partial"] = int(num_partial)
    if num_empty is not None:
        ctx["num_empty"] = int(num_empty)
    if num_pots is not None:
        ctx["num_pots"] = int(num_pots)
    return ctx


def _pots_have_ready_soup(current_context: Dict[str, Any]) -> bool:
    if (current_context.get("num_ready") or 0) >= 1:
        return True
    return current_context.get("pot_status") in ("ready", "ready_or_just_emptied")


def _pots_need_onions(pot_status: Optional[str]) -> bool:
    return pot_status in (
        "empty",
        "partial",
        "one_empty",
        "one_partial",
        "needs_onions",
        None,
    )


# When a counter_circuit skill is injected, entropy comm should broadcast the same
# relay contract the planner sees — not a generic "I intend to {mla}".
_COUNTER_CIRCUIT_SKILL_COMM: Dict[str, Tuple[str, str]] = {
    "counter_circuit_relay_onions_via_middle_counters": (
        "I will pick up onions and stage them on the middle counter for you to pick up locally.",
        "coordination_ring_relay_onion_pipeline",
    ),
    "counter_circuit_relay_dish_for_delivery": (
        "Soup is ready — I will stage the filled dish on the middle counter for you to deliver.",
        "coordination_ring_stage_dish_on_counter",
    ),
    "counter_circuit_counter_relay_for_onions_and_dishes": (
        "I will use the middle counter relay for onions and dishes to cut cross-map travel.",
        "coordination_ring_counter_relay_intent",
    ),
    "counter_circuit_middle_counter_handoff": (
        "I will pass items through the middle counter for you to pick up on your side.",
        "coordination_ring_counter_relay_intent",
    ),
    "counter_delivery_next_pot_pipeline": (
        "While you deliver soup, I will advance the next pot (onions/dish) instead of duplicating delivery.",
        "coordination_ring_parallel_delivery_intent",
    ),
    "counter_circuit_parallel_delivery_and_next_pot_start": (
        "I will deliver while you keep the next pot moving with onions.",
        "coordination_ring_parallel_delivery_intent",
    ),
}


def _build_skill_injected_comm_message(
    layout: str,
    mode: str,
    skill_retrieval_log: Optional[Dict[str, Any]],
) -> Tuple[Optional[str], Optional[str]]:
    """Map injected skill node_id to relay/coordination broadcast (counter_circuit first)."""
    if not skill_retrieval_log or not skill_retrieval_log.get("injected"):
        return None, None
    layout = (layout or "").strip()
    if layout != "counter_circuit":
        return None, None

    node_id = skill_retrieval_log.get("retrieved_node_id")
    if not node_id:
        return None, None

    entry = _COUNTER_CIRCUIT_SKILL_COMM.get(str(node_id))
    if not entry:
        nid = str(node_id).lower()
        if "relay_onion" in nid or "relay_onions" in nid:
            entry = _COUNTER_CIRCUIT_SKILL_COMM[
                "counter_circuit_relay_onions_via_middle_counters"
            ]
        elif "relay_dish" in nid:
            entry = _COUNTER_CIRCUIT_SKILL_COMM["counter_circuit_relay_dish_for_delivery"]
        elif "counter_relay" in nid or "middle_counter" in nid:
            entry = _COUNTER_CIRCUIT_SKILL_COMM[
                "counter_circuit_counter_relay_for_onions_and_dishes"
            ]
        elif "next_pot" in nid or "parallel_delivery" in nid:
            entry = _COUNTER_CIRCUIT_SKILL_COMM["counter_delivery_next_pot_pipeline"]

    if not entry:
        return None, None

    message, template_id = entry
    if mode == "coordination_request" and "middle counter" in message.lower():
        message = message.replace("I will ", "Urgent: ", 1)
        if template_id == "coordination_ring_counter_relay_intent":
            template_id = "coordination_ring_counter_relay_urgent"
        elif template_id == "coordination_ring_relay_onion_pipeline":
            template_id = "coordination_ring_stage_onion_on_counter"
    return message, template_id


def _build_coordination_ring_relay_message(
    mode: str,
    current_context: Dict[str, Any],
    *,
    selected_mla: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """
    State-aware middle-counter relay messages (coordination_ring, counter_circuit).

    Uses live counter supply (onion/dish on shared counter) plus held-object
    status to produce actionable handoff intents, not generic relay slogans.
    """
    self_status = current_context.get("self_status")
    teammate_status = current_context.get("teammate_status")
    pot_status = current_context.get("pot_status")
    counter_onion = current_context.get("counter_has_onion")
    counter_dish = current_context.get("counter_has_dish")
    urgent = mode == "coordination_request"

    if counter_onion is True:
        if self_status == "holding_nothing":
            if urgent:
                return (
                    "Urgent: an onion is on the middle counter — pick it up and "
                    "put_onion_in_pot now instead of walking the long way.",
                    "coordination_ring_counter_onion_waiting_urgent",
                )
            return (
                "Middle counter has an onion ready — I will pick it up and feed the pot.",
                "coordination_ring_pickup_counter_onion",
            )
        if self_status == "holding_onion" and teammate_status == "holding_nothing":
            if urgent:
                return (
                    "Urgent: I already hold an onion — please take the counter onion "
                    "and use the middle-counter relay.",
                    "coordination_ring_counter_onion_waiting_urgent",
                )
            return (
                "I already hold an onion — please pick up the counter onion while I "
                "continue the pot pipeline.",
                "coordination_ring_partner_pickup_counter_onion",
            )

    if counter_dish is True and pot_status in (
        "ready",
        "ready_or_just_emptied",
        "cooking",
    ):
        if self_status == "holding_nothing":
            if urgent:
                return (
                    "Urgent: a dish is on the middle counter — pick it up to "
                    "fill_dish_with_soup / deliver_soup now.",
                    "coordination_ring_counter_dish_waiting_urgent",
                )
            return (
                "Middle counter has a dish ready — I will pick it up to fill or deliver soup.",
                "coordination_ring_pickup_counter_dish",
            )
        if self_status == "holding_dish" and teammate_status == "holding_nothing":
            return (
                "I hold a dish — please take the counter dish for fill/delivery via relay.",
                "coordination_ring_pickup_counter_dish",
            )

    if self_status == "holding_onion" and counter_onion is False:
        if selected_mla in ("place_obj_on_counter",) or urgent:
            if urgent:
                return (
                    "Urgent: I am placing this onion on the middle counter — pick it up "
                    "on your side for a fast relay.",
                    "coordination_ring_stage_onion_on_counter",
                )
            return (
                "I will place this onion on the middle counter for you to pick up.",
                "coordination_ring_stage_onion_on_counter",
            )

    if (
        self_status == "holding_dish"
        and counter_dish is False
        and pot_status in ("ready", "ready_or_just_emptied")
    ):
        return (
            "I will stage this dish on the middle counter so you can fill/deliver soup.",
            "coordination_ring_stage_dish_on_counter",
        )

    if (
        _pots_need_onions(pot_status)
        and self_status == "holding_nothing"
        and counter_onion is False
        and counter_dish is False
    ):
        return (
            "Pots still need onions — I will fetch onions and stage on the middle counter "
            "when that is faster than both of us crossing the ring.",
            "coordination_ring_relay_onion_pipeline",
        )

    if (
        teammate_status == "holding_onion"
        and counter_onion is False
        and self_status == "holding_nothing"
        and _pots_need_onions(pot_status)
    ):
        return (
            "Please stage your onion on the middle counter — I will pick it up and keep "
            "the pot moving.",
            "coordination_ring_stage_onion_on_counter",
        )

    return None, None


def build_layout_specific_message(
    layout: str,
    mode: str,
    current_context: Dict[str, Any],
    skill_retrieval_log: Optional[Dict[str, Any]] = None,
    selected_mla: Optional[str] = None,
) -> Tuple[Optional[str], Optional[str]]:
    """Return (message, template_id) or (None, None) to fall back to generic templates."""
    identifiers, _ = collect_skill_identifiers(skill_retrieval_log)
    self_status = current_context.get("self_status")
    teammate_status = current_context.get("teammate_status")
    pot_status = current_context.get("pot_status")
    layout = (layout or "").strip()

    def _kw(*keys: str) -> bool:
        return any(_has_skill_keyword(identifiers, k) for k in keys)

    if layout == "coordination_ring":
        state_msg, state_tid = _build_coordination_ring_relay_message(
            mode,
            current_context,
            selected_mla=selected_mla,
        )
        if state_msg and state_tid:
            return state_msg, state_tid

        if mode == "intent_broadcast":
            if _kw("counter_relay", "middle_counter", "handoff", "relay"):
                return (
                    "I will use the middle counter relay for faster handoff.",
                    "coordination_ring_counter_relay_intent",
                )
            if _kw(
                "delivery_while_next_pot_started",
                "parallel_roles",
                "delivery_and_next_pot",
            ):
                return (
                    "I will handle delivery while you keep the next pot moving.",
                    "coordination_ring_parallel_delivery_intent",
                )
            if _kw("post_delivery_immediate_onion_restart", "onion_restart"):
                return (
                    "After delivery, I will restart onion supply immediately.",
                    "coordination_ring_onion_restart_intent",
                )
            if selected_mla in ("place_obj_on_counter",):
                return (
                    "I will stage the item on the middle counter for fast relay.",
                    "coordination_ring_stage_counter_intent",
                )
            if skill_retrieval_log and skill_retrieval_log.get("reason") == "skill_graph_not_found_yet":
                return (
                    "I will use the middle counter relay when helpful and avoid duplicating your route.",
                    "coordination_ring_cold_start_intent",
                )
            return (
                "I will use the middle counter relay when helpful and avoid duplicating your route.",
                "coordination_ring_default_intent",
            )

        if mode == "coordination_request":
            if _kw("counter_relay", "middle_counter", "handoff", "relay"):
                return (
                    "Urgent: use the middle counter relay now. "
                    "Passing dish/onion through the counter is faster than both agents walking around.",
                    "coordination_ring_counter_relay_urgent",
                )
            if self_status == "holding_dish" and teammate_status == "holding_dish":
                return (
                    "Urgent: do not duplicate delivery. "
                    "One agent should deliver, the other should restart onions or use the middle counter relay.",
                    "coordination_ring_dual_dish_urgent",
                )
            if pot_status in ("ready", "ready_or_just_emptied"):
                return (
                    "Urgent: coordinate delivery now. "
                    "One agent should fill and deliver while the other starts the next pot.",
                    "coordination_ring_ready_soup_urgent",
                )
            return (
                "Urgent: use counter relay and split roles. "
                "One agent delivers, the other keeps onions moving for the next soup.",
                "coordination_ring_split_roles_urgent",
            )

    if layout == "cramped_room":
        if mode == "intent_broadcast":
            if self_status == "holding_dish" and pot_status == "cooking":
                return (
                    "I am holding a dish and will wait without blocking the pot.",
                    "cramped_room_wait_dish_intent",
                )
            if selected_mla == "put_onion_in_pot":
                return (
                    "I will keep the pot pipeline moving with onions.",
                    "cramped_room_onion_pipeline_intent",
                )
            return (
                "I will avoid blocking the pot and keep a complementary role.",
                "cramped_room_complementary_intent",
            )

        if mode == "coordination_request":
            if self_status == "holding_dish" and teammate_status == "holding_dish":
                return (
                    "Urgent: both of us holding dishes will block delivery. "
                    "One should deliver, the other should clear path or refill onions.",
                    "cramped_room_dual_dish_urgent",
                )
            if pot_status in ("ready", "ready_or_just_emptied"):
                return (
                    "Urgent: soup is ready. "
                    "One agent should fill and deliver, the other should immediately refill onions.",
                    "cramped_room_ready_soup_urgent",
                )
            return (
                "Urgent: avoid blocking the pot. "
                "Split roles now: one handles delivery, the other refills or clears path.",
                "cramped_room_split_roles_urgent",
            )

    if layout == "counter_circuit":
        agent_idx = current_context.get("agent_idx")
        skill_msg, skill_tid = _build_skill_injected_comm_message(
            layout, mode, skill_retrieval_log
        )
        if skill_msg and skill_tid:
            if agent_idx == 0 and skill_tid in (
                "coordination_ring_stage_dish_on_counter",
                "coord_ready_soup_pickup_dish",
            ):
                return (
                    "I will stage items on the middle counter — Player 1 owns fill/deliver when soup is ready.",
                    "coordination_ring_stage_dish_on_counter",
                )
            if agent_idx == 1 and skill_tid == "coordination_ring_relay_onion_pipeline":
                return (
                    "Soup ready on my side — I will pickup_dish/fill/deliver; please keep staging onions on the counter.",
                    "coordination_ring_parallel_delivery_intent",
                )
            return skill_msg, skill_tid

        state_msg, state_tid = _build_coordination_ring_relay_message(
            mode,
            current_context,
            selected_mla=selected_mla,
        )
        if state_msg and state_tid:
            if agent_idx == 0 and state_tid in (
                "coordination_ring_pickup_counter_dish",
                "coordination_ring_stage_dish_on_counter",
            ):
                return (
                    "I will stage this dish on the middle counter for Player 1 to fill and deliver.",
                    "coordination_ring_stage_dish_on_counter",
                )
            if agent_idx == 1 and state_tid in (
                "coordination_ring_stage_onion_on_counter",
                "coordination_ring_relay_onion_pipeline",
            ) and _pots_have_ready_soup(current_context):
                return (
                    "Soup is ready — I will pickup_dish and fill/deliver; keep relaying onions for the next pot.",
                    "coord_ready_soup_pickup_dish",
                )
            return state_msg, state_tid

        if mode == "intent_broadcast":
            if agent_idx == 0:
                return (
                    "Player 0: I will supply onions and use the middle counter relay for Player 1.",
                    "coordination_ring_relay_onion_pipeline",
                )
            if agent_idx == 1:
                return (
                    "Player 1: I will run dish->fill->deliver when soup is ready and use counter relay from Player 0.",
                    "coordination_ring_parallel_delivery_intent",
                )
            if _kw("counter_relay", "middle_counter", "handoff", "relay", "shared_counter"):
                return (
                    "I will use the middle counter relay on counter_circuit for faster handoff.",
                    "coordination_ring_counter_relay_intent",
                )
            if _kw(
                "delivery_while_next_pot_started",
                "parallel_roles",
                "delivery_and_next_pot",
                "next_pot",
            ):
                return (
                    "I will handle delivery while you keep the next pot moving.",
                    "coordination_ring_parallel_delivery_intent",
                )
            if _kw("relay_onion", "relay_onions", "stage_onion"):
                return (
                    "I will stage onions on the middle counter for you to pick up.",
                    "coordination_ring_relay_onion_pipeline",
                )
            if _kw("relay_dish", "dish_delivery", "stage_dish"):
                return (
                    "I will stage dishes on the middle counter for you to fill and deliver.",
                    "coordination_ring_stage_dish_on_counter",
                )
            return (
                "On counter_circuit I will use middle-counter relay when it saves travel.",
                "coordination_ring_default_intent",
            )

        if mode == "coordination_request":
            if _pots_have_ready_soup(current_context):
                if agent_idx == 0:
                    return (
                        "Urgent: soup is ready — Player 1 pickup_dish/fill/deliver; I will supply the next pot via counter relay.",
                        "coordination_ring_relay_onion_pipeline",
                    )
                if self_status == "holding_nothing":
                    return (
                        "Urgent: soup is ready — I will pickup_dish and fill/deliver now.",
                        "coord_ready_soup_pickup_dish",
                    )
                if self_status == "holding_dish":
                    return (
                        "Urgent: soup is ready — I will fill_dish_with_soup and deliver now.",
                        "coord_ready_soup_fill_now",
                    )
                if self_status == "holding_soup":
                    return (
                        "Urgent: soup is ready — I will deliver_soup now.",
                        "coord_ready_soup_deliver_now",
                    )
                return (
                    "Urgent: soup is ready — coordinate pickup_dish, fill, and deliver.",
                    "coord_ready_soup_urgent",
                )
            if _kw("counter_relay", "middle_counter", "handoff", "relay", "shared_counter"):
                return (
                    "Urgent: use the middle counter relay now — stage or pick up on the counter.",
                    "coordination_ring_counter_relay_urgent",
                )
            if self_status == "holding_dish" and teammate_status == "holding_dish":
                return (
                    "Urgent: do not duplicate delivery. "
                    "One agent delivers; the other uses counter relay or restarts onions.",
                    "coordination_ring_dual_dish_urgent",
                )
            return (
                "Urgent: counter_circuit relay — pass onions/dishes through the middle counter.",
                "coordination_ring_counter_relay_urgent",
            )

    if layout == "forced_coordination":
        agent_idx = current_context.get("agent_idx")
        self_status = current_context.get("self_status")
        if mode == "intent_broadcast" and _pots_have_ready_soup(current_context):
            if agent_idx == 1:
                if self_status == "holding_dish":
                    return (
                        "I will place this dish on the shared counter for Player 0 to fill and deliver.",
                        "fc_p1_stage_dish_intent",
                    )
                if self_status == "holding_onion":
                    return (
                        "I will place this onion on the shared counter for Player 0.",
                        "fc_p1_stage_onion_intent",
                    )
                return (
                    "Soup is ready — I will pick up a dish and place it on the counter for Player 0.",
                    "fc_p1_supply_dish_intent",
                )
            if self_status == "holding_soup":
                return ("I will deliver_soup now.", "fc_p0_deliver_intent")
            if self_status == "holding_dish":
                return (
                    "I will fill_dish_with_soup and deliver.",
                    "fc_p0_fill_intent",
                )
            if current_context.get("counter_has_dish") is True:
                return (
                    "Soup is ready — I will pickup_dish from the counter, fill, and deliver.",
                    "fc_p0_score_from_counter_dish",
                )
            return (
                "Soup is ready — waiting for a dish on the shared counter to pickup and deliver.",
                "fc_p0_wait_counter_dish",
            )
        if mode == "coordination_request" and _pots_have_ready_soup(current_context):
            if agent_idx == 1:
                return (
                    "Urgent: soup is ready — place a dish on the shared counter for Player 0 to score.",
                    "fc_p1_urgent_stage_dish",
                )
            return (
                "Urgent: soup is ready — please place a dish on the shared counter for me to pickup.",
                "fc_p0_urgent_request_dish",
            )

    return None, None


def _generic_outgoing_message(
    mode: str,
    current_context: Dict[str, Any],
    selected_mla: Optional[str] = None,
) -> Tuple[str, str]:
    self_status = current_context.get("self_status")
    teammate_status = current_context.get("teammate_status")
    pot_status = current_context.get("pot_status")
    progress_status = current_context.get("progress_status")

    if mode == "minimal":
        if selected_mla:
            return f"Continuing {selected_mla}.", "minimal_continue_mla"
        return "Continuing current subtask.", "minimal_continue"

    if mode == "intent_broadcast":
        if selected_mla:
            return f"I intend to {selected_mla}.", "intent_selected_mla"
        if _pots_have_ready_soup(current_context):
            if self_status == "holding_soup":
                return "I will deliver_soup now.", "coord_ready_soup_deliver_now"
            if self_status == "holding_dish":
                return "I will fill_dish_with_soup now.", "coord_ready_soup_fill_now"
            if current_context.get("counter_has_dish") is True:
                return (
                    "Soup is ready — I will pickup_dish from the counter and fill.",
                    "coord_ready_soup_pickup_dish",
                )
            return (
                "Soup is ready — I will pickup_dish and fill/deliver.",
                "coord_ready_soup_pickup_dish",
            )
        if self_status == "holding_dish" and pot_status == "cooking":
            return (
                "I am holding a dish and waiting for soup without blocking.",
                "intent_wait_soup",
            )
        if self_status == "holding_onion":
            return "I will continue onion/pot progress.", "intent_onion_progress"
        return (
            "I will keep my current role and avoid duplicating your subtask.",
            "intent_complementary_role",
        )

    if self_status == "holding_dish" and teammate_status == "holding_dish":
        return (
            "Urgent: both of us may be holding dishes. "
            "One agent should deliver, while the other clears path or restarts onions.",
            "coord_dual_dish_urgent",
        )
    if _pots_have_ready_soup(current_context):
        if self_status == "holding_soup":
            return (
                "Urgent: soup is ready — I will deliver_soup now.",
                "coord_ready_soup_deliver_now",
            )
        if self_status == "holding_dish":
            return (
                "Urgent: soup is ready — I will fill_dish_with_soup now.",
                "coord_ready_soup_fill_now",
            )
        if current_context.get("counter_has_dish") is True:
            return (
                "Urgent: soup is ready — I will pickup_dish from the counter and fill.",
                "coord_ready_soup_pickup_dish",
            )
        return (
            "Urgent: soup is ready — I will pickup_dish and fill/deliver now. "
            "Please refill onions or stage on counter.",
            "coord_ready_soup_pickup_dish",
        )
    if progress_status in _LONG_NO_PROGRESS:
        return (
            "Urgent: progress is low. "
            "Please commit to a complementary role so we stop duplicating actions.",
            "coord_low_progress_urgent",
        )
    return (
        "Urgent: coordinate roles now. "
        "One agent should handle delivery while the other keeps the next pot moving.",
        "coord_split_roles_urgent",
    )


def extract_top_skill(skill_retrieval_log: Optional[Dict[str, Any]]) -> Optional[str]:
    if not skill_retrieval_log:
        return None
    for key in ("selected_nodes", "seed_nodes", "expanded_nodes", "reranked_nodes"):
        nodes = skill_retrieval_log.get(key)
        if not isinstance(nodes, list) or not nodes:
            continue
        first = nodes[0]
        if isinstance(first, dict):
            nid = first.get("node_id")
            if nid:
                return str(nid)
    rid = skill_retrieval_log.get("retrieved_node_id")
    return str(rid) if rid else None


def compute_entropy_info(
    current_context: Dict[str, Any],
    skill_retrieval_log: Optional[Dict[str, Any]],
    partner_plan: Optional[Dict[str, Any]] = None,
    partner_comm: Optional[Dict[str, Any]] = None,
    *,
    ws: float = 0.45,
    wg: float = 0.25,
    wc: float = 0.30,
    low_threshold: float = 0.35,
    high_threshold: float = 0.65,
    coop_gate: float = 0.45,
    cold_start_coop_gate: float = 0.65,
    cold_start_intent: bool = True,
    high_mode_requires_coop: bool = True,
) -> EntropyInfo:
    scores = extract_candidate_scores(skill_retrieval_log)
    h_skill = normalized_entropy_from_scores(scores)
    top_gap = (
        scores[0] - scores[1] if len(scores) >= 2 else (scores[0] if scores else None)
    )
    h_graph, graph_debug = compute_graph_uncertainty(skill_retrieval_log)
    h_coop, coop_rules = compute_coop_uncertainty(
        current_context, partner_plan, partner_comm
    )
    h_comm = aggregate_comm_entropy(h_skill, h_graph, h_coop, ws=ws, wg=wg, wc=wc)

    critical_conflict, critical_rules = detect_critical_conflict(
        current_context, partner_plan, partner_comm
    )
    skill_reason = (skill_retrieval_log or {}).get("reason")
    mode, policy_reason, policy_debug = choose_comm_mode_with_policy(
        h_comm,
        h_coop,
        low_threshold=low_threshold,
        high_threshold=high_threshold,
        coop_gate=coop_gate,
        cold_start_coop_gate=cold_start_coop_gate,
        skill_retrieval_reason=skill_reason,
        critical_conflict=critical_conflict,
        cold_start_intent=cold_start_intent,
        high_mode_requires_coop=high_mode_requires_coop,
    )
    layout = (current_context.get("layout") or "").strip()
    if layout == "counter_circuit":
        pot_ready = (current_context.get("num_ready") or 0) >= 1 or (
            current_context.get("pot_status")
            in ("ready", "ready_or_just_emptied")
        )
        if pot_ready and mode == "minimal":
            mode = "intent_broadcast"
            policy_reason = "counter_circuit_ready_boost_intent"
            policy_debug = {
                **policy_debug,
                "final_mode": mode,
                "mode_policy_reason": policy_reason,
                "counter_circuit_ready_boost": True,
            }
    _, skill_ids_used = collect_skill_identifiers(skill_retrieval_log)

    reason = (
        f"h_comm={h_comm:.3f} -> {mode} ({policy_reason}); "
        f"original={policy_debug.get('original_mode')}"
    )
    return EntropyInfo(
        h_skill=h_skill,
        h_graph=h_graph,
        h_coop=h_coop,
        h_comm=h_comm,
        mode=mode,
        reason=reason,
        debug={
            "candidate_scores": scores,
            "skill_score_top_gap": top_gap,
            "skill_entropy_score_count": len(scores),
            "graph_coverage": graph_debug,
            "coop_rules_triggered": coop_rules,
            "critical_conflict": critical_conflict,
            "critical_rules": critical_rules,
            "skill_retrieval_reason": skill_reason,
            "original_mode": policy_debug.get("original_mode"),
            "final_mode": mode,
            "mode_policy_reason": policy_reason,
            "cold_start_override": policy_debug.get("cold_start_override", False),
            "skill_identifiers_used": skill_ids_used,
        },
    )


def build_outgoing_message(
    mode: str,
    current_context: Dict[str, Any],
    top_skill: Optional[str] = None,
    selected_mla: Optional[str] = None,
    *,
    skill_retrieval_log: Optional[Dict[str, Any]] = None,
    use_layout_templates: bool = True,
) -> Dict[str, Any]:
    layout = current_context.get("layout") or ""
    intent = selected_mla or top_skill or "continue_current_plan"
    target = None
    message = ""
    reason = f"mode={mode}"
    layout_template = None

    if use_layout_templates:
        message, layout_template = build_layout_specific_message(
            layout,
            mode,
            current_context,
            skill_retrieval_log=skill_retrieval_log,
            selected_mla=selected_mla,
        )
        if message:
            reason = layout_template or "layout_specific"
            if mode == "coordination_request":
                target = "teammate"
            structured = _structured_fields_from_source(
                template_id=layout_template,
                top_skill=top_skill,
                selected_mla=selected_mla,
            )
            return {
                "mode": mode,
                "message": message,
                "intent": structured.get("intent") or intent,
                "target": target,
                "reason": reason,
                "layout_message_template": layout_template,
                "role_self": structured.get("role_self"),
                "role_partner": structured.get("role_partner"),
                "target_object": structured.get("target_object"),
                "target_location": structured.get("target_location"),
                "message_source": structured.get("message_source"),
                "message_template": structured.get("message_template"),
            }

    message, generic_reason = _generic_outgoing_message(
        mode, current_context, selected_mla=selected_mla
    )
    reason = generic_reason
    if mode == "coordination_request":
        target = "teammate"
    structured = _structured_fields_from_source(
        generic_reason=generic_reason,
        top_skill=top_skill,
        selected_mla=selected_mla,
    )

    return {
        "mode": mode,
        "message": message,
        "intent": structured.get("intent") or intent,
        "target": target,
        "reason": reason,
        "layout_message_template": layout_template,
        "role_self": structured.get("role_self"),
        "role_partner": structured.get("role_partner"),
        "target_object": structured.get("target_object"),
        "target_location": structured.get("target_location"),
        "message_source": structured.get("message_source"),
        "message_template": structured.get("message_template"),
    }


def _entropy_component_values(
    entropy_info: EntropyInfo | Dict[str, Any],
) -> Tuple[float, float, float, float]:
    if isinstance(entropy_info, EntropyInfo):
        return (
            entropy_info.h_skill,
            entropy_info.h_graph,
            entropy_info.h_coop,
            entropy_info.h_comm,
        )
    return (
        float(entropy_info.get("h_skill", 0.0)),
        float(entropy_info.get("h_graph", 0.0)),
        float(entropy_info.get("h_coop", 0.0)),
        float(entropy_info.get("h_comm", 0.0)),
    )


def _partner_message_text(partner_comm: Optional[Dict[str, Any]]) -> str:
    if not partner_comm:
        return ""
    parts = [
        partner_comm.get("message") or "",
        partner_comm.get("intent") or "",
        partner_comm.get("mode") or "",
    ]
    return " ".join(str(p) for p in parts).lower()


def _message_has_action_keywords(text: str) -> bool:
    action_tokens = (
        "deliver",
        "delivery",
        "onion",
        "counter",
        "relay",
        "handoff",
        "fill",
        "refill",
        "pot",
        "urgent",
        "soup",
        "stage",
    )
    return any(tok in text for tok in action_tokens)


def infer_partner_message_effects(
    partner_comm: Optional[Dict[str, Any]],
    current_context: Dict[str, Any],
    skill_retrieval_log: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Rule-based estimate of how partner_comm would adjust entropy components."""
    effects: List[str] = []
    reason_tags: List[str] = []
    reduces_coop = 0.0
    reduces_skill = 0.0
    reduces_graph = 0.0
    increases_uncertainty = 0.0

    partner_message = (partner_comm.get("message") or "").strip()
    partner_intent = partner_comm.get("intent")
    if not partner_comm or (not partner_message and not partner_intent):
        return {
            "effects": effects,
            "reduces_coop": reduces_coop,
            "reduces_skill": reduces_skill,
            "reduces_graph": reduces_graph,
            "increases_uncertainty": increases_uncertainty,
            "reason_tags": reason_tags,
        }

    if partner_intent == "middle_counter_relay":
        reduces_coop += 0.20
        reduces_graph += 0.05
        effects.append("partner_suggests_counter_relay")
        reason_tags.append("counter_relay_reduces_path_conflict_structured")

    if partner_intent == "serve_ready_soup":
        reduces_coop += 0.25
        reduces_skill += 0.05
        effects.append("partner_commits_ready_soup_scoring")
        reason_tags.append("ready_soup_scoring_structured")

    if partner_intent == "delivery_next_pot_split":
        reduces_coop += 0.20
        effects.append("partner_commits_delivery_next_pot_split")
        reason_tags.append("delivery_next_pot_split_structured")

    if partner_intent == "avoid_duplicate_delivery":
        reduces_coop += 0.25
        effects.append("partner_warns_duplicate_delivery")
        reason_tags.append("duplicate_delivery_structured")

    text = _partner_message_text(partner_comm)
    layout = (current_context.get("layout") or "").strip()
    self_status = current_context.get("self_status")
    pot_status = current_context.get("pot_status")
    identifiers, _ = collect_skill_identifiers(skill_retrieval_log)
    id_blob = " ".join(identifiers)

    delivery_kw = (
        "deliver",
        "delivery",
        "fill and deliver",
        "handle delivery",
    )
    if any(kw in text for kw in delivery_kw):
        skill_delivery_context = any(
            tok in id_blob for tok in ("deliver", "delivery", "dish")
        )
        if self_status == "holding_dish" or skill_delivery_context:
            reduces_coop += 0.25
            reduces_skill += 0.05
            effects.append("partner_commits_delivery")
            reason_tags.append("partner_delivery_reduces_duplicate_delivery")

    refill_kw = (
        "onion",
        "next pot",
        "restart onion",
        "refill",
        "pot moving",
        "pot progress",
    )
    if any(kw in text for kw in refill_kw):
        near_delivery = self_status in (
            "holding_dish",
            "holding_soup",
        ) or pot_status in ("ready", "ready_or_just_emptied", "cooking")
        if near_delivery:
            reduces_coop += 0.20
            effects.append("partner_commits_refill")
            reason_tags.append("partner_refill_reduces_role_overlap")

    relay_kw = (
        "middle counter",
        "counter relay",
        "handoff",
        "stage item",
        "pass through counter",
        "on the middle counter",
        "stage this onion",
        "stage this dish",
        "pick it up",
    )
    if layout == "coordination_ring" and any(kw in text for kw in relay_kw):
        reduces_coop += 0.20
        reduces_graph += 0.05
        effects.append("partner_suggests_counter_relay")
        reason_tags.append("counter_relay_reduces_path_conflict")
        if current_context.get("counter_has_onion") is True and self_status == "holding_nothing":
            reduces_coop += 0.10
            effects.append("partner_signals_counter_onion_pickup")
            reason_tags.append("counter_onion_pickup_clear")
        if current_context.get("counter_has_dish") is True and self_status == "holding_nothing":
            reduces_coop += 0.10
            effects.append("partner_signals_counter_dish_pickup")
            reason_tags.append("counter_dish_pickup_clear")

    if partner_comm.get("mode") == "coordination_request":
        reduces_coop += 0.10
        effects.append("partner_requests_coordination")
        reason_tags.append("explicit_coordination_request")

    generic_kw = (
        "i am uncertain",
        "share your current plan",
        "continue current subtask",
    )
    if any(kw in text for kw in generic_kw) and not _message_has_action_keywords(text):
        increases_uncertainty += 0.03
        effects.append("generic_or_low_information_message")
        reason_tags.append("message_too_generic")

    return {
        "effects": effects,
        "reduces_coop": reduces_coop,
        "reduces_skill": reduces_skill,
        "reduces_graph": reduces_graph,
        "increases_uncertainty": increases_uncertainty,
        "reason_tags": reason_tags,
    }


def estimate_entropy_after_partner_message(
    entropy_info: EntropyInfo | Dict[str, Any],
    partner_comm: Optional[Dict[str, Any]],
    current_context: Dict[str, Any],
    skill_retrieval_log: Optional[Dict[str, Any]] = None,
    *,
    ws: float = 0.45,
    wg: float = 0.25,
    wc: float = 0.30,
) -> Dict[str, Any]:
    """Approximate H_comm after incorporating partner message (no skill re-retrieval)."""
    h_skill_before, h_graph_before, h_coop_before, h_comm_before = _entropy_component_values(
        entropy_info
    )
    effect_info = infer_partner_message_effects(
        partner_comm, current_context, skill_retrieval_log
    )

    h_skill_after = _clamp(h_skill_before - effect_info["reduces_skill"])
    h_graph_after = _clamp(h_graph_before - effect_info["reduces_graph"])
    h_coop_after = _clamp(
        h_coop_before
        - effect_info["reduces_coop"]
        + effect_info["increases_uncertainty"]
    )
    h_comm_after = aggregate_comm_entropy(
        h_skill_after, h_graph_after, h_coop_after, ws=ws, wg=wg, wc=wc
    )
    delta_h = h_comm_after - h_comm_before

    return {
        "h_before": h_comm_before,
        "h_after": h_comm_after,
        "delta_h": delta_h,
        "h_skill_before": h_skill_before,
        "h_skill_after": h_skill_after,
        "h_graph_before": h_graph_before,
        "h_graph_after": h_graph_after,
        "h_coop_before": h_coop_before,
        "h_coop_after": h_coop_after,
        "effects": effect_info["effects"],
        "adjustments": effect_info["effects"],
        "reason_tags": effect_info["reason_tags"],
        "reduces_skill": effect_info["reduces_skill"],
        "reduces_graph": effect_info["reduces_graph"],
        "reduces_coop": effect_info["reduces_coop"],
        "increases_uncertainty": effect_info["increases_uncertainty"],
    }


def decide_partner_message_adoption_rule_based(
    partner_comm: Optional[Dict[str, Any]],
    current_context: Dict[str, Any],
    h_comm: float,
) -> Dict[str, Any]:
    if not partner_comm or not (partner_comm.get("message") or "").strip():
        return {"adopted": False, "reason": "no_partner_message", "method": "rule_based"}

    mode = partner_comm.get("mode")
    if mode == "coordination_request":
        return {
            "adopted": True,
            "reason": "partner_requests_coordination",
            "method": "rule_based",
        }

    if h_comm >= 0.35 and mode in ("intent_broadcast", "coordination_request"):
        return {
            "adopted": True,
            "reason": "partner_message_relevant_under_uncertainty",
            "method": "rule_based",
        }

    msg_lower = (partner_comm.get("message") or "").lower()
    if "holding dish" in msg_lower and current_context.get("self_status") == "holding_dish":
        return {
            "adopted": True,
            "reason": "reduces_duplicate_dish_uncertainty",
            "method": "rule_based",
        }

    return {
        "adopted": False,
        "reason": "low_uncertainty_or_irrelevant",
        "method": "rule_based",
    }


def decide_partner_message_adoption(
    partner_comm: Optional[Dict[str, Any]],
    current_context: Dict[str, Any],
    entropy_info: Optional[EntropyInfo | Dict[str, Any]] = None,
    skill_retrieval_log: Optional[Dict[str, Any]] = None,
    *,
    h_comm: Optional[float] = None,
    use_delta_reception: bool = True,
    delta_threshold: float = 0.05,
    ws: float = 0.45,
    wg: float = 0.25,
    wc: float = 0.30,
) -> Dict[str, Any]:
    if not partner_comm or not (partner_comm.get("message") or "").strip():
        return {"adopted": False, "reason": "no_partner_message", "method": "none"}

    if h_comm is None and entropy_info is not None:
        h_comm = _entropy_component_values(entropy_info)[3]

    if use_delta_reception and entropy_info is not None:
        delta_result = estimate_entropy_after_partner_message(
            entropy_info,
            partner_comm,
            current_context,
            skill_retrieval_log,
            ws=ws,
            wg=wg,
            wc=wc,
        )

        if delta_result["delta_h"] <= -delta_threshold:
            return {
                "adopted": True,
                "reason": "entropy_reduced_by_partner_message",
                "method": "delta_h_comm",
                **delta_result,
            }

        if (
            partner_comm.get("mode") == "coordination_request"
            and "partner_requests_coordination" in delta_result.get("effects", [])
        ):
            return {
                "adopted": True,
                "reason": "partner_requests_coordination_weak_accept",
                "method": "delta_h_comm_with_rule_fallback",
                **delta_result,
            }

        return {
            "adopted": False,
            "reason": "no_entropy_reduction",
            "method": "delta_h_comm",
            **delta_result,
        }

    return decide_partner_message_adoption_rule_based(
        partner_comm, current_context, float(h_comm or 0.0)
    )


_SCORING_SAFETY_NOTE = (
    "This coordination contract is a short-term role constraint, not a hard command. "
    "Do not follow it if it is illegal, stale, or blocks an immediate scoring opportunity. "
    "If you can immediately score and partner is not clearly already scoring, "
    "complete the scoring action."
)


def _scoring_safety_lines(current_context: Dict[str, Any]) -> List[str]:
    """Level-1 guards: legality and immediate scoring beat adopted contract."""
    lines = [
        "Level 1 (highest): legality and immediate scoring.",
        "- Never choose an illegal MLA.",
        "- Never ignore an immediately available scoring action if you are the only "
        "agent able to complete it.",
    ]
    self_status = current_context.get("self_status")
    pot_status = current_context.get("pot_status")
    if self_status == "holding_soup":
        lines.append(
            "- If holding soup and deliver_soup is legal, deliver_soup remains top priority."
        )
    if _pots_have_ready_soup(current_context) and self_status == "holding_nothing":
        lines.append(
            "- At least one pot is READY: pickup_dish (counter first if HAS dish), "
            "then fill_dish_with_soup / deliver_soup. Do not wait or fetch onions first."
        )
    if self_status == "holding_dish" and pot_status in (
        "ready",
        "ready_or_just_emptied",
    ):
        lines.append(
            "- If holding dish and soup is ready, you may still fill/deliver when partner "
            "is not clearly handling delivery."
        )
    if pot_status not in ("ready", "ready_or_just_emptied"):
        lines.append(
            "- If pots still need onions and partner did not commit refill, continue "
            "pickup_onion / put_onion_in_pot when appropriate."
        )
    if current_context.get("layout") == "coordination_ring":
        if current_context.get("counter_has_onion") is True:
            lines.append(
                "- Middle counter has an onion: prefer pickup_onion from the counter "
                "over a long ring walk when legal."
            )
        if current_context.get("counter_has_dish") is True:
            lines.append(
                "- Middle counter has a dish: prefer pickup_dish from the counter for "
                "fill/deliver when soup is ready or cooking."
            )
    return lines


def _message_implies_delivery_commit(message: str) -> bool:
    msg = (message or "").lower()
    if not msg:
        return False
    # Vague coordination questions must not be read as "partner already delivers".
    if "coordinate" in msg or "who should" in msg or "who will" in msg:
        if "deliver" in msg and not any(
            p in msg
            for p in (
                "i will deliver",
                "i'll deliver",
                "i am delivering",
                "handling delivery",
                "my job is delivery",
                "deliver_soup now",
            )
        ):
            return False
    strong = (
        "i will deliver",
        "i'll deliver",
        "i am delivering",
        "handling delivery",
        "handle delivery",
        "deliver_soup now",
        "deliver soup now",
        "my job is delivery",
    )
    return any(k in msg for k in strong)


def _message_implies_refill_commit(message: str) -> bool:
    msg = (message or "").lower()
    if not msg:
        return False
    if "coordinate" in msg or "who should" in msg or "who will" in msg:
        return False
    return any(
        kw in msg
        for kw in (
            "i will refill",
            "restart onion",
            "next pot moving",
            "keep the pot moving",
            "refill onions",
            "put_onion_in_pot",
        )
    )


def _contract_payload_for_intent(
    intent: str,
    message: str,
    current_context: Dict[str, Any],
) -> Dict[str, Any]:
    """Build prefer/avoid/contract_text for a resolved contract intent."""
    layout = (current_context.get("layout") or "").strip()
    agent_idx = current_context.get("agent_idx")
    is_cc = layout == "counter_circuit"
    is_fc = layout == "forced_coordination"

    if intent == "middle_counter_relay":
        counter_onion = current_context.get("counter_has_onion") is True
        counter_dish = current_context.get("counter_has_dish") is True
        prefer_mlas = [
            "pickup_onion",
            "put_onion_in_pot",
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "place_obj_on_counter",
        ]
        contract_text = (
            "Adopted coordination contract: partner is using the middle counter relay. "
            "Prefer pickup from the shared middle counter when an item is staged there, "
            "then continue the pot/delivery pipeline. Avoid duplicating the same pickup route."
        )
        if counter_onion:
            prefer_mlas = [
                "pickup_onion",
                "put_onion_in_pot",
                "pickup_dish",
                "fill_dish_with_soup",
                "deliver_soup",
            ]
            contract_text = (
                "Adopted coordination contract: middle counter has an onion. "
                "Prefer pickup_onion from the counter (not a long dispenser walk), then "
                "put_onion_in_pot. Do not also fetch a duplicate onion unless pots are full."
            )
        elif counter_dish:
            prefer_mlas = [
                "pickup_dish",
                "fill_dish_with_soup",
                "deliver_soup",
                "pickup_onion",
                "put_onion_in_pot",
            ]
            contract_text = (
                "Adopted coordination contract: middle counter has a dish. "
                "Prefer pickup_dish from the counter, then fill_dish_with_soup / deliver_soup "
                "when soup is ready."
            )
        payload = {
            "contract_intent": intent,
            "role_guidance": "Partner is preparing or using a middle-counter relay.",
            "prefer_mlas": prefer_mlas,
            "avoid_mlas": [
                "duplicate_pickup_onion_route",
                "duplicate_pickup_dish_route",
            ],
            "contract_text": contract_text,
        }
        if is_cc and agent_idx == 0:
            payload["prefer_mlas"] = [
                "pickup_onion",
                "put_onion_in_pot",
                "place_obj_on_counter",
            ]
            payload["avoid_mlas"] = ["pickup_dish", "fill_dish_with_soup", "wait(1)"]
        elif is_cc and agent_idx == 1:
            if current_context.get("counter_has_dish") is True:
                payload["prefer_mlas"] = [
                    "pickup_dish",
                    "fill_dish_with_soup",
                    "deliver_soup",
                ]
            else:
                payload["prefer_mlas"] = [
                    "pickup_dish",
                    "fill_dish_with_soup",
                    "deliver_soup",
                    "pickup_onion",
                ]
            payload["avoid_mlas"] = ["place_obj_on_counter", "wait(1)"]
        return payload
    if intent == "serve_ready_soup":
        if is_cc and agent_idx == 0:
            return {
                "contract_intent": intent,
                "role_guidance": "Soup ready — Player 0 advances next pot.",
                "prefer_mlas": ["pickup_onion", "put_onion_in_pot", "place_obj_on_counter"],
                "avoid_mlas": ["pickup_dish", "fill_dish_with_soup", "wait(1)"],
                "contract_text": (
                    "Adopted contract (counter_circuit P0): soup is ready — Player 1 delivers. "
                    "You must pickup_onion / put_onion_in_pot for the next pot; never wait idle."
                ),
            }
        if is_fc and agent_idx == 0:
            prefer_mlas = ["pickup_dish", "fill_dish_with_soup", "deliver_soup"]
            if current_context.get("counter_has_dish") is not True:
                prefer_mlas = ["wait(1)"]
            return {
                "contract_intent": intent,
                "role_guidance": "Soup ready — Player 0 scores from the shared counter.",
                "prefer_mlas": prefer_mlas,
                "avoid_mlas": [
                    "pickup_onion",
                    "put_onion_in_pot",
                    "place_obj_on_counter",
                ],
                "contract_text": (
                    "Adopted contract (forced_coordination P0): soup is ready. "
                    "Pickup_dish from the shared counter (when staged), fill_dish_with_soup, "
                    "then deliver_soup. Do not fetch onions until delivery is underway."
                ),
            }
        if is_fc and agent_idx == 1:
            return {
                "contract_intent": intent,
                "role_guidance": "Soup ready — Player 1 supplies via the shared counter.",
                "prefer_mlas": [
                    "place_obj_on_counter",
                    "pickup_dish",
                    "pickup_onion",
                ],
                "avoid_mlas": [
                    "fill_dish_with_soup",
                    "deliver_soup",
                    "put_onion_in_pot",
                    "wait(1)",
                ],
                "contract_text": (
                    "Adopted contract (forced_coordination P1): soup is ready. "
                    "Place a dish on the shared counter for Player 0 to fill and deliver. "
                    "You cannot reach the pot or serving area — never fill or deliver."
                ),
            }
        prefer = [
            "pickup_dish",
            "fill_dish_with_soup",
            "deliver_soup",
            "pickup_onion",
            "put_onion_in_pot",
        ]
        if current_context.get("counter_has_dish") is True:
            prefer = [
                "pickup_dish",
                "fill_dish_with_soup",
                "deliver_soup",
            ]
        return {
            "contract_intent": intent,
            "role_guidance": "Soup is ready — scoring pipeline takes priority.",
            "prefer_mlas": prefer,
            "avoid_mlas": [
                "wait(1)",
                "duplicate_pickup_onion_while_soup_ready",
                "place_obj_on_counter",
            ],
            "contract_text": (
                "Adopted coordination contract: soup is ready in the pot. "
                "Priority is pickup_dish (from counter if available), fill_dish_with_soup, "
                "then deliver_soup. Do not idle or fetch more onions while ready soup waits."
            ),
        }
    if intent == "delivery_next_pot_split":
        if is_cc and agent_idx == 0:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner delivers — P0 runs next-pot supply.",
                "prefer_mlas": ["pickup_onion", "put_onion_in_pot", "place_obj_on_counter"],
                "avoid_mlas": ["pickup_dish", "wait(1)"],
                "contract_text": (
                    "Adopted contract (counter_circuit P0): partner is delivering — "
                    "immediately advance the next pot with onions (or counter relay)."
                ),
            }
        if is_cc and agent_idx == 1:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner supplies — P1 owns delivery when ready.",
                "prefer_mlas": [
                    "pickup_dish",
                    "fill_dish_with_soup",
                    "deliver_soup",
                ],
                "avoid_mlas": ["pickup_onion", "place_obj_on_counter"],
                "contract_text": (
                    "Adopted contract (counter_circuit P1): partner is supplying — "
                    "if soup is ready, run pickup_dish -> fill -> deliver now."
                ),
            }
        return {
            "contract_intent": intent,
            "role_guidance": "Partner intends a delivery/next-pot split.",
            "prefer_mlas": [
                "pickup_onion",
                "put_onion_in_pot",
                "place_obj_on_counter",
                "wait(1)",
            ],
            "avoid_mlas": [
                "duplicate_pickup_dish",
                "duplicate_fill_dish_with_soup",
            ],
            "contract_text": (
                "Adopted coordination contract: partner intends a delivery/next-pot split. "
                "Avoid duplicating delivery if partner is closer or already committed. "
                "Prefer keeping the next pot moving, refilling onions, clearing path, "
                "or staging items."
            ),
        }
    if intent == "intent_wait_soup":
        num_pots = int(current_context.get("num_pots") or 0)
        two_pots = num_pots >= 2 or (
            (current_context.get("num_cooking") or 0)
            + (current_context.get("num_partial") or 0)
            + (current_context.get("num_empty") or 0)
            >= 2
        )
        if is_fc and agent_idx == 1:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner waits at pot — P1 keeps supplying counter.",
                "prefer_mlas": ["pickup_onion", "place_obj_on_counter", "pickup_dish"],
                "avoid_mlas": ["fill_dish_with_soup", "deliver_soup", "wait(1)"],
                "contract_text": (
                    "Adopted contract (FC P1): Player 0 will wait with dish at the pot. "
                    "You cannot score — keep staging onions/dishes on the shared counter."
                ),
            }
        if is_fc and agent_idx == 0:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner supplies — P0 waits at pot with dish.",
                "prefer_mlas": ["wait(1)", "pickup_dish"],
                "avoid_mlas": ["pickup_onion", "put_onion_in_pot"],
                "contract_text": (
                    "Adopted contract (FC P0): hold dish and wait(1) near the cooking pot; "
                    "do not fetch onions while soup finishes."
                ),
            }
        if two_pots and _pots_need_onions(current_context.get("pot_status")):
            return {
                "contract_intent": intent,
                "role_guidance": "Partner waits at one pot — you work the other pot.",
                "prefer_mlas": ["pickup_onion", "put_onion_in_pot", "place_obj_on_counter"],
                "avoid_mlas": ["wait(1)", "pickup_dish", "fill_dish_with_soup"],
                "contract_text": (
                    "Adopted contract: teammate is waiting with dish at a pot. "
                    "Two pots — focus on the other pot (onions), do not duplicate wait."
                ),
            }
        return {
            "contract_intent": intent,
            "role_guidance": "Partner waits at pot — complementary action only.",
            "prefer_mlas": [
                "pickup_onion",
                "put_onion_in_pot",
                "place_obj_on_counter",
                "wait(1)",
            ],
            "avoid_mlas": ["duplicate_pickup_dish", "duplicate_fill_dish_with_soup"],
            "contract_text": (
                "Adopted contract: teammate waits with dish at the pot. "
                "Single pot — do not idle at the same pot; refill path or wait briefly elsewhere."
            ),
        }
    if intent == "avoid_duplicate_delivery":
        if is_cc and agent_idx == 0:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner delivers — P0 must not duplicate dish chain.",
                "prefer_mlas": ["pickup_onion", "put_onion_in_pot", "place_obj_on_counter"],
                "avoid_mlas": ["pickup_dish", "fill_dish_with_soup", "wait(1)"],
                "contract_text": (
                    "Adopted contract (counter_circuit P0): partner handles delivery — "
                    "you supply the next pot (pickup_onion), do not wait."
                ),
            }
        if is_cc and agent_idx == 1:
            return {
                "contract_intent": intent,
                "role_guidance": "Avoid duplicate delivery — P1 scores if soup ready.",
                "prefer_mlas": [
                    "pickup_dish",
                    "fill_dish_with_soup",
                    "deliver_soup",
                ],
                "avoid_mlas": ["wait(1)", "place_obj_on_counter"],
                "contract_text": (
                    "Adopted contract (counter_circuit P1): do not place dishes on counter "
                    "while soup is ready — fill and deliver."
                ),
            }
        return {
            "contract_intent": intent,
            "role_guidance": "Partner warns about duplicate dish/delivery conflict.",
            "prefer_mlas": [
                "pickup_onion",
                "put_onion_in_pot",
                "wait(1)",
                "place_obj_on_counter",
            ],
            "avoid_mlas": [
                "duplicate_pickup_dish",
                "duplicate_fill_dish_with_soup",
            ],
            "contract_text": (
                "Adopted coordination contract: avoid duplicate dish/delivery. "
                "If partner is handling delivery, choose a complementary role such as "
                "refilling onions, clearing the path, or waiting briefly instead of "
                "also filling the same soup."
            ),
        }
    if intent == "partner_commits_delivery":
        if is_cc and agent_idx == 0:
            return {
                "contract_intent": intent,
                "role_guidance": "Partner delivers — P0 next-pot supply.",
                "prefer_mlas": ["pickup_onion", "put_onion_in_pot", "place_obj_on_counter"],
                "avoid_mlas": ["pickup_dish", "wait(1)"],
                "contract_text": (
                    "Adopted contract (counter_circuit P0): partner is delivering — "
                    "pickup_onion and keep the next pot moving immediately."
                ),
            }
        return {
            "contract_intent": intent,
            "role_guidance": "Partner commits to delivery.",
            "prefer_mlas": [
                "pickup_onion",
                "put_onion_in_pot",
                "place_obj_on_counter",
                "wait(1)",
            ],
            "avoid_mlas": [
                "duplicate_pickup_dish",
                "duplicate_fill_dish_with_soup",
            ],
            "contract_text": (
                "Adopted coordination contract: partner commits to delivery. "
                "Avoid duplicate pickup_dish or fill_dish_with_soup unless partner "
                "cannot complete delivery. Prefer onion refill, counter relay, "
                "clear path, or next-pot preparation."
            ),
        }
    if intent == "partner_commits_refill":
        return {
            "contract_intent": intent,
            "role_guidance": "Partner commits to refill or next-pot progress.",
            "prefer_mlas": [
                "pickup_dish",
                "fill_dish_with_soup",
                "deliver_soup",
                "place_obj_on_counter",
            ],
            "avoid_mlas": ["duplicate_pickup_onion"],
            "contract_text": (
                "Adopted coordination contract: partner commits to refill or next-pot "
                "progress. Prefer delivery, dish preparation, or counter relay if soup "
                "is cooking/ready. Do not abandon an immediate delivery opportunity."
            ),
        }
    return {
        "contract_intent": intent or "unknown",
        "role_guidance": "Partner coordination intent (general).",
        "prefer_mlas": [],
        "avoid_mlas": [],
        "contract_text": message or "Adopted coordination contract: follow complementary roles.",
    }


def build_coordination_contract_guidance(
    partner_comm: Optional[Dict[str, Any]],
    partner_adoption: Optional[Dict[str, Any]],
    current_context: Dict[str, Any],
    mode: Optional[str] = None,
    *,
    current_timestep: Optional[int] = None,
    contract_ttl_steps: int = 8,
) -> Dict[str, Any]:
    """Short-term coordination contract only when selective reception adopted."""
    inactive = {
        "contract_active": False,
        "contract_reason": (
            (partner_adoption or {}).get("reason", "not_adopted")
            if partner_adoption
            else "no_partner_adoption"
        ),
        "contract_text": (
            "Partner message was not adopted because it did not reduce communication "
            "uncertainty. Treat it as non-binding context and do not change your role "
            "only because of it."
        ),
        "safety_note": _SCORING_SAFETY_NOTE,
    }
    if not partner_adoption or not partner_adoption.get("adopted"):
        inactive["contract_reason"] = inactive["contract_reason"] or "partner_message_not_adopted"
        return inactive

    partner_comm = partner_comm or {}
    message = (partner_comm.get("message") or "").strip()
    intent = partner_comm.get("intent")
    partner_timestep = partner_comm.get("timestep")
    ctx_step = current_timestep if current_timestep is not None else current_context.get(
        "timestep"
    )
    message_age = None
    if partner_timestep is not None and ctx_step is not None:
        try:
            message_age = int(ctx_step) - int(partner_timestep)
        except (TypeError, ValueError):
            message_age = None
        if message_age is not None and message_age > contract_ttl_steps:
            return {
                "contract_active": False,
                "contract_reason": "stale_partner_message",
                "contract_text": (
                    "Partner message is stale; do not change your role only because of it. "
                    "Use default scoring priorities."
                ),
                "message_age": message_age,
                "safety_note": _SCORING_SAFETY_NOTE,
                "validity_note": "Contract expired; state may have changed.",
            }

    resolved_intent = intent
    if resolved_intent in (
        "continue_current_plan",
        "execute_pickup_onion",
        None,
        "",
    ) or str(resolved_intent).startswith("execute_"):
        if _message_implies_delivery_commit(message):
            resolved_intent = "partner_commits_delivery"
        elif _message_implies_refill_commit(message):
            resolved_intent = "partner_commits_refill"

    payload = _contract_payload_for_intent(resolved_intent or "", message, current_context)
    validity = (
        "Use this partner message only if it still matches the current state."
        if message_age is None
        else f"Message age={message_age} step(s); contract valid within TTL={contract_ttl_steps}."
    )

    return {
        "contract_active": True,
        "contract_reason": partner_adoption.get("reason", "entropy_adopted"),
        "contract_intent": payload.get("contract_intent"),
        "role_guidance": payload.get("role_guidance"),
        "prefer_mlas": payload.get("prefer_mlas", []),
        "avoid_mlas": payload.get("avoid_mlas", []),
        "validity_note": validity,
        "safety_note": _SCORING_SAFETY_NOTE,
        "contract_text": payload.get("contract_text", ""),
        "message_age": message_age,
        "partner_selected_mla": partner_comm.get("selected_mla")
        or partner_comm.get("post_planner_selected_mla"),
        "communication_mode": mode,
    }


def _format_contract_prompt_section(
    contract_guidance: Dict[str, Any],
    current_context: Dict[str, Any],
) -> List[str]:
    lines: List[str] = []
    lines.extend(_scoring_safety_lines(current_context))
    lines.append(
        "Level 2: entropy-adopted coordination contract (only when active below)."
    )
    lines.append(
        "Level 3: default scoring pipeline when no active contract or contract conflicts "
        "with Level 1."
    )
    lines.append(
        "Only entropy-adopted partner messages can override default pipeline heuristics. "
        "Ignored partner messages must not change the current role."
    )
    lines.append("")

    if contract_guidance.get("contract_active"):
        lines.append("### Entropy-adopted coordination contract")
        if contract_guidance.get("contract_intent"):
            lines.append(f"Partner intent: {contract_guidance['contract_intent']}")
        if contract_guidance.get("role_guidance"):
            lines.append(f"Guidance: {contract_guidance['role_guidance']}")
        if contract_guidance.get("contract_text"):
            lines.append(contract_guidance["contract_text"])
        prefer = contract_guidance.get("prefer_mlas") or []
        avoid = contract_guidance.get("avoid_mlas") or []
        if prefer:
            lines.append(f"Prefer: {', '.join(prefer[:6])}.")
        if avoid:
            lines.append(f"Avoid: {', '.join(avoid[:4])}.")
        if contract_guidance.get("validity_note"):
            lines.append(f"Validity: {contract_guidance['validity_note']}")
        lines.append(f"Safety: {contract_guidance.get('safety_note', _SCORING_SAFETY_NOTE)}")
    else:
        lines.append("### Partner message reception")
        lines.append(contract_guidance.get("contract_text", ""))
        lines.append(
            "Use default scoring priorities unless the current state itself requires "
            "coordination."
        )
        lines.append(f"Safety: {contract_guidance.get('safety_note', _SCORING_SAFETY_NOTE)}")
    return lines


def _layout_planner_hints(layout: str, mode: str) -> List[str]:
    if layout == "coordination_ring":
        if mode == "coordination_request":
            return [
                "- Resolve the conflict immediately.",
                "- Avoid both agents doing the same delivery/fill action.",
                "- Use counter relay or split delivery/next-pot roles when possible.",
            ]
        return [
            "- Treat messages as coordination hints, not hard commands.",
            "- Prefer complementary roles over duplicate actions.",
            "- In coordination_ring, use the shared middle counter for onion/dish relay.",
            "- If counter has onion: pickup_onion from counter, then put_onion_in_pot.",
            "- If counter has dish: pickup_dish from counter, then fill/deliver when soup ready.",
            "- If holding onion/dish and partner is far: place_obj_on_counter, partner picks up.",
            "- If delivery is handled by one agent, the other should start or continue the next pot.",
        ]
    if layout == "cramped_room":
        if mode == "coordination_request":
            return [
                "- Resolve the conflict immediately.",
                "- Avoid blocking the pot or duplicating delivery.",
                "- One agent delivers; the other refills onions or clears path.",
            ]
        return [
            "- Treat messages as coordination hints, not hard commands.",
            "- Avoid blocking the pot; keep roles complementary.",
        ]
    if mode == "coordination_request":
        return [
            "- Resolve the conflict immediately.",
            "- Avoid duplicate fill/delivery; choose complementary roles.",
        ]
    return [
        "- Treat messages as coordination hints, not hard commands.",
        "- Prefer complementary roles over duplicate actions.",
    ]


def format_entropy_comm_prompt_block(
    entropy_info: Dict[str, Any],
    outgoing_comm: Dict[str, Any],
    partner_comm: Optional[Dict[str, Any]],
    adoption: Dict[str, Any],
    *,
    layout: str = "",
    contract_guidance: Optional[Dict[str, Any]] = None,
    current_context: Optional[Dict[str, Any]] = None,
    current_timestep: Optional[int] = None,
    contract_ttl_steps: int = 8,
) -> str:
    mode = entropy_info.get("mode") or "minimal"
    layout = layout or ""

    if mode == "minimal" and not (partner_comm or {}).get("message"):
        return (
            "### Adaptive communication context\n"
            "Communication mode: minimal.\n"
            "Planner instruction: continue the best current subtask and avoid "
            "unnecessary role changes.\n"
        )

    lines = [
        "### Adaptive communication context",
        f"Communication mode: {mode}",
    ]

    if layout == "coordination_ring" and current_context:
        co = current_context.get("counter_has_onion")
        cd = current_context.get("counter_has_dish")
        if co is not None or cd is not None:
            onion_txt = (
                "yes" if co is True else "no" if co is False else "unknown"
            )
            dish_txt = (
                "yes" if cd is True else "no" if cd is False else "unknown"
            )
            lines.append(
                f"Middle counter supply: onion={onion_txt}, dish={dish_txt}."
            )

    outgoing_msg = (outgoing_comm.get("message") or "").strip()
    if outgoing_msg:
        prefix = (
            "My urgent message to teammate"
            if mode == "coordination_request"
            else "My message to teammate"
        )
        lines.append(f"{prefix}: {outgoing_msg}")

    partner_msg = (partner_comm or {}).get("message") or ""
    if partner_msg:
        lines.append(f"Partner message: {partner_msg}")
        partner_mla = (partner_comm or {}).get("selected_mla") or (
            partner_comm or {}
        ).get("post_planner_selected_mla")
        if partner_mla:
            lines.append(f"Partner last selected action: {partner_mla}.")
        delta_h = adoption.get("delta_h")
        if adoption.get("adopted"):
            if delta_h is not None and adoption.get("method", "").startswith("delta_h"):
                lines.append(
                    "Partner message adoption: adopted, because it reduced "
                    "communication uncertainty."
                )
                lines.append(f"Estimated ΔH_comm = {delta_h:+.2f}.")
            else:
                lines.append("Partner message adoption: adopted.")
        else:
            if delta_h is not None and adoption.get("method", "").startswith("delta_h"):
                lines.append(
                    "Partner message adoption: ignored, because it did not reduce "
                    "communication uncertainty."
                )
                lines.append(f"Estimated ΔH_comm = {delta_h:+.2f}.")
            else:
                lines.append(
                    f"Partner message adoption: not adopted "
                    f"({adoption.get('reason', 'unknown')})."
                )

    if contract_guidance is None:
        contract_guidance = build_coordination_contract_guidance(
            partner_comm,
            adoption,
            current_context or {},
            mode=mode,
            current_timestep=current_timestep,
            contract_ttl_steps=contract_ttl_steps,
        )

    lines.append("")
    contract_lines = _format_contract_prompt_section(
        contract_guidance, current_context or {}
    )
    lines.extend(contract_lines)
    lines.append("")
    lines.append("Planner instruction:")
    lines.extend(_layout_planner_hints(layout, mode))
    return "\n".join(lines) + "\n"


def entropy_info_to_dict(info: EntropyInfo) -> Dict[str, Any]:
    return asdict(info)


def build_entropy_comm_log_payload(
    *,
    enabled: bool,
    entropy_info: Optional[EntropyInfo] = None,
    outgoing_comm: Optional[Dict[str, Any]] = None,
    partner_comm: Optional[Dict[str, Any]] = None,
    adoption: Optional[Dict[str, Any]] = None,
    coordination_contract: Optional[Dict[str, Any]] = None,
    error: Optional[str] = None,
) -> Dict[str, Any]:
    if not enabled:
        return {"enabled": False}
    if error:
        return {
            "enabled": True,
            "error": error,
            "entropy": {
                "h_skill": 0.0,
                "h_graph": 0.0,
                "h_coop": 0.0,
                "h_comm": 0.0,
                "mode": "minimal",
            },
            "outgoing_message": "",
            "partner_message": "",
            "partner_adoption": {"adopted": False, "reason": "error_fallback"},
            "debug": {},
        }
    info = entropy_info or EntropyInfo(0, 0, 0, 0, "minimal", "fallback")
    dbg = dict(info.debug or {})
    if outgoing_comm:
        if outgoing_comm.get("layout_message_template"):
            dbg["layout_message_template"] = outgoing_comm.get("layout_message_template")
    adoption_payload = adoption or {"adopted": False, "reason": "none"}
    oc = outgoing_comm or {}
    if oc.get("message"):
        dbg["outgoing_message_board"] = oc.get("message")
    if oc.get("outgoing_message_pre_planner"):
        dbg["outgoing_message_pre_planner"] = oc.get("outgoing_message_pre_planner")
    if oc.get("message_preserved_after_planner") is not None:
        dbg["message_preserved_after_planner"] = oc.get("message_preserved_after_planner")
    if oc.get("selected_mla_attached"):
        dbg["selected_mla_attached"] = oc.get("selected_mla_attached")
    if oc.get("intent"):
        dbg["intent"] = oc.get("intent")
    if oc.get("role_self"):
        dbg["role_self"] = oc.get("role_self")
    if oc.get("role_partner"):
        dbg["role_partner"] = oc.get("role_partner")
    if oc.get("message_source"):
        dbg["message_source"] = oc.get("message_source")
    if oc.get("message_template"):
        dbg["message_template"] = oc.get("message_template")
    if oc.get("message_overwrite_reason"):
        dbg["message_overwrite_reason"] = oc.get("message_overwrite_reason")
    if adoption_payload.get("method"):
        dbg["adoption_method"] = adoption_payload.get("method")
    if adoption_payload.get("delta_h") is not None:
        dbg["delta_h"] = adoption_payload.get("delta_h")
        dbg["h_before"] = adoption_payload.get("h_before")
        dbg["h_after"] = adoption_payload.get("h_after")
    if adoption_payload.get("effects"):
        dbg["adoption_effects"] = adoption_payload.get("effects")
    if adoption_payload.get("reason_tags"):
        dbg["adoption_reason_tags"] = adoption_payload.get("reason_tags")
    return {
        "enabled": True,
        "entropy": {
            "h_skill": info.h_skill,
            "h_graph": info.h_graph,
            "h_coop": info.h_coop,
            "h_comm": info.h_comm,
            "mode": info.mode,
        },
        "outgoing_message": (outgoing_comm or {}).get("message") or "",
        "partner_message": (partner_comm or {}).get("message") or "",
        "partner_adoption": adoption or {"adopted": False, "reason": "none"},
        "outgoing_message_pre_planner": dbg.get("outgoing_message_pre_planner")
        or (outgoing_comm or {}).get("outgoing_message_pre_planner"),
        "outgoing_message_board": dbg.get("outgoing_message_board")
        or (outgoing_comm or {}).get("message"),
        "message_preserved_after_planner": dbg.get("message_preserved_after_planner"),
        "selected_mla_attached": dbg.get("selected_mla_attached"),
        "intent": dbg.get("intent") or (outgoing_comm or {}).get("intent"),
        "role_self": dbg.get("role_self") or (outgoing_comm or {}).get("role_self"),
        "role_partner": dbg.get("role_partner")
        or (outgoing_comm or {}).get("role_partner"),
        "message_source": dbg.get("message_source")
        or (outgoing_comm or {}).get("message_source"),
        "message_template": dbg.get("message_template")
        or (outgoing_comm or {}).get("message_template"),
        "debug": dbg,
        "original_mode": dbg.get("original_mode"),
        "final_mode": dbg.get("final_mode", info.mode),
        "mode_policy_reason": dbg.get("mode_policy_reason"),
        "cold_start_override": dbg.get("cold_start_override", False),
        "critical_conflict": dbg.get("critical_conflict", False),
        "critical_rules": dbg.get("critical_rules", []),
        "layout_message_template": dbg.get("layout_message_template"),
        "skill_identifiers_used": dbg.get("skill_identifiers_used", []),
        "coordination_contract": coordination_contract
        or (adoption or {}).get("coordination_contract"),
    }


def build_debug_jsonl_record(
    *,
    episode_id: Optional[int],
    timestep: int,
    player_id: int,
    entropy_info: EntropyInfo,
    skill_retrieval_log: Optional[Dict[str, Any]],
    partner_comm: Optional[Dict[str, Any]],
    outgoing_comm: Dict[str, Any],
    adoption: Dict[str, Any],
) -> Dict[str, Any]:
    nodes: List[str] = []
    if skill_retrieval_log:
        for key in ("selected_nodes", "seed_nodes"):
            for n in skill_retrieval_log.get(key) or []:
                if isinstance(n, dict) and n.get("node_id"):
                    nodes.append(str(n["node_id"]))
    dbg = entropy_info.debug or {}
    return {
        "episode_id": episode_id,
        "timestep": timestep,
        "player_id": player_id,
        "h_skill": entropy_info.h_skill,
        "h_graph": entropy_info.h_graph,
        "h_coop": entropy_info.h_coop,
        "h_comm": entropy_info.h_comm,
        "mode": entropy_info.mode,
        "original_mode": dbg.get("original_mode"),
        "mode_policy_reason": dbg.get("mode_policy_reason"),
        "cold_start_override": dbg.get("cold_start_override", False),
        "critical_conflict": dbg.get("critical_conflict", False),
        "critical_rules": dbg.get("critical_rules", []),
        "layout_message_template": outgoing_comm.get("layout_message_template")
        or dbg.get("layout_message_template"),
        "candidate_scores": extract_candidate_scores(skill_retrieval_log),
        "skill_nodes": nodes[:8],
        "skill_identifiers_used": dbg.get("skill_identifiers_used", []),
        "partner_mode": (partner_comm or {}).get("mode"),
        "partner_message": (partner_comm or {}).get("message") or "",
        "outgoing_message": outgoing_comm.get("message") or "",
        "adopted_partner_message": bool(adoption.get("adopted")),
        "adoption_reason": adoption.get("reason") or "",
        "adoption_method": adoption.get("method"),
        "delta_h": adoption.get("delta_h"),
        "h_before": adoption.get("h_before"),
        "h_after": adoption.get("h_after"),
        "adoption_effects": adoption.get("effects") or adoption.get("adjustments") or [],
        "adoption_reason_tags": adoption.get("reason_tags") or [],
        "message_preserved_after_planner": outgoing_comm.get("message_preserved_after_planner"),
        "selected_mla_attached": outgoing_comm.get("selected_mla_attached"),
        "comm_intent": outgoing_comm.get("intent"),
        "comm_role_self": outgoing_comm.get("role_self"),
        "comm_role_partner": outgoing_comm.get("role_partner"),
        "coordination_contract": adoption.get("coordination_contract"),
    }
