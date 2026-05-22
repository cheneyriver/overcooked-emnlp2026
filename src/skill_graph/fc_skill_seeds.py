"""Canonical FC skill nodes distilled from high-scoring lite+skill_graph runs (~220 mean).

Used to seed online graphs and LLM extraction fallbacks — complements lite_correct_action,
does not replace it.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

_FC_DOMAIN = {
    "layout": "forced_coordination",
    "p0_algo": "ProAgent",
    "p1_algo": "ProAgent",
    "agent_pair": "ProAgent-ProAgent",
    "domain_id": "forced_coordination__ProAgent__ProAgent",
}


def fc_baseline_skill_nodes() -> List[Dict[str, Any]]:
    """Return stable FC memory nodes (high-score run + deadlock fixes)."""
    return [
        {
            "node_id": "forced_coordination_post_delivery_restart_wait_for_counter_supply",
            "context": {
                "layout": "forced_coordination",
                "agent_pair": "ProAgent-ProAgent",
                "team_phase": "post_delivery_restart",
                "pot_status": "empty_or_reset",
                "self_status": "holding_nothing",
                "teammate_status": "holding_onion_or_empty",
                "progress_status": "reward_or_delivery_nearby",
            },
            "keywords": [
                "forced_coordination",
                "post_delivery_restart",
                "player0",
                "wait_for_counter_supply",
                "shared_counter",
                "coordination_skill",
            ],
            "content": (
                "After deliver_soup on forced_coordination, Player 0 cannot reach "
                "dispensers. Wait(1) at the shared counter until Player 1 places an "
                "onion or dish, then pickup from counter only (never pickup_onion when "
                "counter has NO onion)."
            ),
            "code_hint": ["wait(1)", "pickup_onion", "pickup_dish"],
            "stats": {"support_count": 13, "utility": 0.87, "confidence": 1.0},
        },
        {
            "node_id": "forced_coordination_p1_counter_onion_relay",
            "context": {
                "layout": "forced_coordination",
                "agent_pair": "ProAgent-ProAgent",
                "team_phase": "onion_supply",
                "pot_status": "has_1_onion",
                "self_status": "holding_nothing",
                "teammate_status": "unknown_or_complementary",
                "progress_status": "normal",
            },
            "keywords": [
                "forced_coordination",
                "player1",
                "supplier",
                "pickup_onion",
                "place_obj_on_counter",
                "shared_counter",
                "coordination_skill",
            ],
            "content": (
                "Player 1 (supplier): when pots still need onions, loop "
                "pickup_onion from dispenser -> place_obj_on_counter on the shared "
                "middle counters so Player 0 can put_onion_in_pot."
            ),
            "code_hint": ["pickup_onion", "place_obj_on_counter"],
            "stats": {"support_count": 10, "utility": 0.85, "confidence": 0.9},
        },
        {
            "node_id": "forced_coordination_p1_supply_dish_while_cooking",
            "context": {
                "layout": "forced_coordination",
                "agent_pair": "ProAgent-ProAgent",
                "team_phase": "dish_supply",
                "pot_status": "cooking",
                "self_status": "holding_nothing",
                "teammate_status": "unknown_or_complementary",
                "progress_status": "normal",
            },
            "keywords": [
                "forced_coordination",
                "player1",
                "pickup_dish",
                "place_obj_on_counter",
                "cooking",
                "no_dish_on_counter",
                "coordination_skill",
            ],
            "content": (
                "Player 1: when any pot is cooking or ready and the shared counter has "
                "NO dish, pickup_dish from the dispenser and place_obj_on_counter "
                "(even if an onion is already on counter for Player 0). Do not wait."
            ),
            "code_hint": ["pickup_dish", "place_obj_on_counter"],
            "stats": {"support_count": 8, "utility": 0.88, "confidence": 0.9},
        },
        {
            "node_id": "forced_coordination_p0_stage_onion_before_dish_chain",
            "context": {
                "layout": "forced_coordination",
                "agent_pair": "ProAgent-ProAgent",
                "team_phase": "dish_delivery",
                "pot_status": "cooking",
                "self_status": "holding_onion",
                "teammate_status": "unknown_or_complementary",
                "progress_status": "normal",
            },
            "keywords": [
                "forced_coordination",
                "player0",
                "holding_onion",
                "place_obj_on_counter",
                "transition_skill",
                "cooking",
                "ready",
            ],
            "content": (
                "Player 0: if you hold an onion but a pot is READY or almost ready, "
                "place_obj_on_counter on the nearest shared counter first to free your "
                "hands, then pickup_dish from counter for fill/deliver."
            ),
            "code_hint": ["place_obj_on_counter", "pickup_dish", "fill_dish_with_soup"],
            "stats": {"support_count": 6, "utility": 0.86, "confidence": 0.88},
        },
        {
            "node_id": "forced_coordination_counter_dish_cap_failure_avoidance",
            "context": {
                "layout": "forced_coordination",
                "agent_pair": "ProAgent-ProAgent",
                "team_phase": "dish_supply",
                "pot_status": "cooking",
                "self_status": "holding_nothing",
                "teammate_status": "unknown_or_complementary",
                "progress_status": "stagnation",
            },
            "keywords": [
                "forced_coordination",
                "shared_counter",
                "dish_cap",
                "failure_avoidance",
                "place_obj_on_counter",
            ],
            "content": (
                "On forced_coordination, never place more than two dishes on the shared "
                "counter — leave a tile for onions. If two dishes are already staged, "
                "pickup_onion or wait instead of adding another dish."
            ),
            "code_hint": ["pickup_onion", "wait(1)"],
            "stats": {"support_count": 4, "utility": 0.8, "confidence": 0.85},
        },
    ]


def merge_fc_baseline_nodes(
    nodes: List[Dict[str, Any]],
    *,
    max_total: int = 8,
) -> List[Dict[str, Any]]:
    """Ensure baseline FC nodes exist; prefer higher support_count on duplicate ids."""
    by_id: Dict[str, Dict[str, Any]] = {}
    for seed in fc_baseline_skill_nodes():
        by_id[seed["node_id"]] = deepcopy(seed)
    for node in nodes or []:
        nid = node.get("node_id")
        if not nid:
            continue
        if nid not in by_id:
            by_id[nid] = node
        else:
            old_sc = (by_id[nid].get("stats") or {}).get("support_count") or 0
            new_sc = (node.get("stats") or {}).get("support_count") or 0
            if new_sc > old_sc:
                by_id[nid] = node
    merged = list(by_id.values())
    merged.sort(
        key=lambda n: (
            (n.get("stats") or {}).get("utility") or 0,
            (n.get("stats") or {}).get("support_count") or 0,
        ),
        reverse=True,
    )
    return merged[:max_total]


def seed_fc_domain_graph(graph: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Merge baseline nodes into a skill_graph.json-shaped dict."""
    g = deepcopy(graph) if graph else {"nodes": [], "edges": [], "episodes": []}
    g["nodes"] = merge_fc_baseline_nodes(list(g.get("nodes") or []))
    g.setdefault("domain", deepcopy(_FC_DOMAIN))
    return g
