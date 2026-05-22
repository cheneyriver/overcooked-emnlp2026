"""Layout-aware environment signals and trigger-first skill retrieval helpers."""

import re
from typing import Any, Dict, List, Optional, Set, Tuple

# Node id substrings that push pickup/put when counters are empty (harmful in FC).
_RECOVERY_PICKUP_HINT_NODES = (
    "recover_from_wrong_object",
    "recover_from_precondition",
    "restart_soup_cycle",
)


def normalize_failure_reason(text: Any) -> str:
    """Map Explainer / validator text to a coarse reason tag for extraction and triggers."""
    if not text:
        return "unknown"
    t = str(text).lower()
    if "no counters have onion" in t or "no counters has onion" in t:
        return "no_onion_on_counter"
    if "no counters have dish" in t or "no counters has dish" in t:
        return "no_dish_on_counter"
    if "no onion" in t and "counter" in t:
        return "no_onion_on_counter"
    if "no dish" in t and "counter" in t:
        return "no_dish_on_counter"
    if "hand is not empty" in t or "hand not empty" in t or (
        "cannot pickup" in t and "not empty" in t
    ):
        return "hand_not_empty"
    if "not holding dish" in t or ("no dish" in t and "hand" in t):
        return "not_holding_dish"
    if "not holding soup" in t or ("no soup" in t and "hand" in t):
        return "not_holding_soup"
    if "holding an onion" in t and "pickup" in t and "dish" in t:
        return "hand_not_empty"
    if "not holding onion" in t or "not hold an onion" in t or "does not hold an onion" in t:
        return "not_holding_onion"
    if "not holding" in t and "onion" in t:
        return "not_holding_onion"
    if "already has 3" in t or ("pot already" in t and "full" in t):
        return "pot_already_full"
    if (
        "already cooking" in t
        or "just started cooking" in t
        or "started cooking" in t
        or "not ready yet" in t
        or "pot has already started" in t
    ):
        return "pot_already_cooking"
    if "pot is empty" in t or "pot empty" in t:
        return "pot_empty"
    if "motion goal" in t or "cannot reach" in t or "path" in t and "block" in t:
        return "path_blocked"
    if "find_motion_goals" in t or "no valid" in t and "pickup" in t:
        return "no_pickup_source"
    return "unknown"


def parse_counter_supply_from_text(text: str) -> Dict[str, bool]:
    """Parse counter onion/dish availability from ProAgent state_prompt lines."""
    t = (text or "").lower()
    has_onion = bool(re.search(r"\d+\s+counters?\s+have\s+onion", t))
    has_dish = bool(re.search(r"\d+\s+counters?\s+have\s+dish", t))
    no_onion = "no counters have onion" in t or "no counters has onion" in t
    no_dish = "no counters have dish" in t or "no counters has dish" in t
    if has_onion:
        no_onion = False
    if has_dish:
        no_dish = False
    return {
        "has_onion_on_counter": has_onion,
        "has_dish_on_counter": has_dish,
        "no_onion_on_counter": no_onion,
        "no_dish_on_counter": no_dish,
        "counter_supply_known": bool(t) and "counters can be visited" in t,
    }


def build_state_prompt_for_agent(agent: Any, state: Any) -> str:
    if agent is None or state is None:
        return ""
    try:
        if hasattr(agent, "generate_state_prompt"):
            return str(agent.generate_state_prompt(state) or "")
    except Exception:
        pass
    return ""


def augment_context_with_environment(
    context: Dict[str, Any],
    *,
    state_prompt: str = "",
    recent_info: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Attach counter_supply and normalized last failure reason to retrieval context."""
    recent = recent_info or {}
    supply = parse_counter_supply_from_text(state_prompt)
    context["counter_supply"] = supply
    if supply.get("counter_supply_known"):
        if supply.get("no_onion_on_counter"):
            context["supply_phase"] = "awaiting_onion_on_counter"
        elif supply.get("no_dish_on_counter") and context.get("pot_status") in (
            "ready",
            "cooking",
        ):
            context["supply_phase"] = "awaiting_dish_on_counter"
        elif supply.get("has_onion_on_counter"):
            context["supply_phase"] = "onion_available_on_counter"
        elif supply.get("has_dish_on_counter"):
            context["supply_phase"] = "dish_available_on_counter"
        else:
            context["supply_phase"] = "counter_mixed_supply"
    else:
        context["supply_phase"] = "unknown"

    raw_reason = recent.get("last_failure_reason")
    if raw_reason:
        context["last_failure_reason_normalized"] = normalize_failure_reason(raw_reason)
    return context


def _find_nodes_by_pattern(skill_nodes: List[Dict[str, Any]], *substrings: str) -> List[Dict[str, Any]]:
    out = []
    for node in skill_nodes:
        nid = (node.get("node_id") or "").lower()
        if any(s in nid for s in substrings):
            out.append(node)
    return out


def should_suppress_node(node: Dict[str, Any], context: Dict[str, Any]) -> bool:
    """Drop harmful nodes given live counter supply (esp. forced_coordination)."""
    nid = (node.get("node_id") or "").lower()
    supply = context.get("counter_supply") or {}
    self_status = context.get("self_status")
    layout = context.get("layout") or ""
    hints = " ".join(node.get("code_hint") or []).lower()

    # Avoid-* nodes must not push pickup_onion when counters lack supply.
    if "avoid" in nid and self_status == "holding_nothing":
        if supply.get("no_onion_on_counter") and "pickup_onion" in hints:
            return True
        if supply.get("no_dish_on_counter") and context.get("pot_status") in (
            "ready",
            "cooking",
            "cooking_or_full",
        ) and "pickup_onion" in hints:
            return True

    if not any(h in nid for h in _RECOVERY_PICKUP_HINT_NODES):
        return False

    if layout == "forced_coordination" or supply.get("counter_supply_known"):
        if supply.get("no_onion_on_counter") and self_status == "holding_nothing":
            if "pickup_onion" in hints:
                return True
        if supply.get("no_dish_on_counter") and self_status == "holding_nothing":
            if context.get("pot_status") in ("ready", "cooking") and "pickup_dish" in nid:
                return True
    return False


def _recent_wait_heavy(recent_info: Optional[Dict[str, Any]], window: int = 2) -> bool:
    """True if the last N completed MLAs were wait (cooldown for wait triggers)."""
    recent = recent_info or {}
    completed = list(recent.get("recent_completed_ml_actions") or [])
    if len(completed) < window:
        return False
    tail = completed[:window]
    return all(str(a).lower().startswith("wait") for a in tail)


def match_situational_triggers(
    context: Dict[str, Any],
    recent_info: Optional[Dict[str, Any]],
    skill_nodes: List[Dict[str, Any]],
) -> Optional[Tuple[Dict[str, Any], float, str]]:
    """
    Trigger-first retrieval: return (node, score, reason_tag) when situation is unambiguous.

    Higher priority than similarity when matched.
    """
    recent = recent_info or {}
    layout = context.get("layout") or ""
    supply = context.get("counter_supply") or {}
    self_status = context.get("self_status")
    pot_status = context.get("pot_status")
    last_failed = _norm_ml_token(recent.get("last_failed_skill"))
    norm_reason = context.get("last_failure_reason_normalized") or normalize_failure_reason(
        recent.get("last_failure_reason")
    )

    # --- Must deliver when holding soup ---
    if self_status == "holding_soup":
        for node in _find_nodes_by_pattern(
            skill_nodes, "must_deliver", "dish_delivery", "deliver_soup"
        ):
            if "deliver" in (node.get("node_id") or "").lower():
                return node, 0.95, "trigger_holding_soup_deliver"

    # --- Counter-restricted layouts: wait for supply ---
    counter_layout = layout in ("forced_coordination",) or supply.get("counter_supply_known")
    if counter_layout and self_status == "holding_nothing":
        if supply.get("no_onion_on_counter") and pot_status in (
            "empty",
            "has_1_onion",
            "has_2_onions",
        ):
            wait_ok = last_failed == "pickup_onion" or norm_reason in (
                "no_onion_on_counter",
                "no_pickup_source",
            )
            if wait_ok and not _recent_wait_heavy(recent):
                for node in _find_nodes_by_pattern(
                    skill_nodes, "wait_for_counter_supply", "counter_pickup"
                ):
                    return node, 0.92, "trigger_wait_for_onion_on_counter"
        if supply.get("no_dish_on_counter") and pot_status in ("ready", "cooking"):
            if last_failed in ("pickup_dish", "fill_dish_with_soup") or norm_reason == (
                "no_dish_on_counter"
            ):
                for node in _find_nodes_by_pattern(
                    skill_nodes, "wait_for_counter_supply", "counter_pickup"
                ):
                    return node, 0.9, "trigger_wait_for_dish_on_counter"

    if layout == "forced_coordination":
        agent_idx = context.get("agent_idx")
        if (
            agent_idx == 1
            and self_status == "holding_nothing"
            and supply.get("no_dish_on_counter")
            and pot_status in ("cooking", "ready", "cooking_or_full")
        ):
            for node in _find_nodes_by_pattern(
                skill_nodes, "p1_supply_dish", "supply_dish_while"
            ):
                return node, 0.93, "trigger_fc_p1_supply_dish"
        if (
            agent_idx == 0
            and self_status == "holding_onion"
            and pot_status in ("cooking", "ready", "cooking_or_full")
        ):
            for node in _find_nodes_by_pattern(
                skill_nodes, "p0_stage_onion", "stage_onion_before"
            ):
                return node, 0.91, "trigger_fc_p0_stage_onion"
        team_phase = context.get("team_phase")
        if (
            agent_idx == 0
            and self_status == "holding_nothing"
            and team_phase in ("post_delivery_restart", "delivery_to_next_cycle")
        ):
            if supply.get("no_onion_on_counter") and supply.get("no_dish_on_counter"):
                for node in _find_nodes_by_pattern(
                    skill_nodes,
                    "post_delivery_restart",
                    "wait_for_counter_supply",
                ):
                    return node, 0.92, "trigger_fc_p0_post_delivery_wait"

    # --- Pot already cooking: do not put more onions ---
    if last_failed == "put_onion_in_pot" and norm_reason in (
        "pot_already_cooking",
        "pot_already_full",
        "soup_not_ready",
    ):
        for node in _find_nodes_by_pattern(skill_nodes, "pot_blocks_put_onion", "pot_state_blocks"):
            return node, 0.88, "trigger_pot_blocks_put_onion"
    if self_status == "holding_onion" and pot_status in ("cooking", "full"):
        for node in _find_nodes_by_pattern(skill_nodes, "pot_blocks_put_onion", "pot_state_blocks"):
            return node, 0.85, "trigger_holding_onion_pot_cooking"

    # --- Wrong object in hand ---
    if self_status == "holding_wrong_object" or norm_reason == "hand_not_empty":
        for node in _find_nodes_by_pattern(skill_nodes, "recover_from_wrong_object", "recover_from_precondition"):
            if not should_suppress_node(node, context):
                return node, 0.86, "trigger_recover_wrong_object"

    return None


def _norm_ml_token(action: Any) -> Optional[str]:
    if action is None:
        return None
    s = str(action).strip().lower().replace("-", "_")
    if s.startswith("wait"):
        return "wait"
    for skill in (
        "deliver_soup",
        "fill_dish_with_soup",
        "put_onion_in_pot",
        "place_obj_on_counter",
        "pickup_dish",
        "pickup_onion",
    ):
        if skill in s:
            return skill
    return None
