"""
Per-layout player responsibilities for dual ProAgent (no global onion_pot / dish_delivery).

Describes what each player must accomplish on this map — especially forced-cooperation
layouts — instead of forcing a single pipeline role across all kitchens.
"""

from __future__ import annotations

from typing import Dict, Optional

# layout -> player_index -> responsibility text (plain English, binding for Planner)
LAYOUT_PLAYER_FUNCTIONS: Dict[str, Dict[int, str]] = {
    "cramped_room": {
        0: (
            "You can reach onion dispensers and pots directly. "
            "Start and refill the soup pipeline: pickup_onion, put_onion_in_pot. "
            "When you hold an onion but both pots are cooking or ready, place_obj_on_counter "
            "or coordinate with your teammate — do not block the serving path."
        ),
        1: (
            "You can reach onion dispensers, dish dispenser, pots, and serving. "
            "When soup is ready: pickup_dish, fill_dish_with_soup, deliver_soup. "
            "When pots still need onions, help with pickup_onion / put_onion_in_pot. "
            "Avoid duplicating the same pickup as your teammate in the same step."
        ),
    },
    "asymmetric_advantages": {
        0: (
            "You have faster access to one side of the kitchen. "
            "Prioritize filling pots with onions and keeping at least one pot supplied. "
            "When your pot is cooking, you may use the second pot or place_obj_on_counter "
            "to hand off to your teammate."
        ),
        1: (
            "You cover the other side and serving. "
            "When soup is ready on your reachable pots: pickup_dish, fill_dish_with_soup, deliver_soup. "
            "When pots need onions on your side, pickup_onion and put_onion_in_pot. "
            "Use both pots in parallel when possible — read counter and pot states each step."
        ),
    },
    "coordination_ring": {
        0: (
            "**Same primary job as Player 1.** If either pot is not full (<3 onions, not cooking), "
            "filling pots is the top priority: pickup_onion or put_onion_in_pot — for BOTH players. "
            "When one pot is already cooking, immediately fill the other pot to 3/3. "
            "Only after every pot is full (cooking/ready) may you pre-stage a dish on the counter. "
            "When soup is READY: pickup_dish, fill_dish_with_soup, deliver_soup — never pickup_onion."
        ),
        1: (
            "**Same primary job as Player 0.** If either pot is not full, filling pots comes first "
            "(pickup_onion / put_onion_in_pot) — do not pickup_dish or idle while onions are still needed. "
            "When one pot cooks, keep supplying the unfull pot until it starts cooking. "
            "Pre-stage dish / counter relay only when NO pot still needs onions. "
            "When any pot is READY: run pickup_dish -> fill -> deliver; never pickup_onion."
        ),
    },
    "forced_coordination": {
        0: (
            "**Forced cooperation — you are the counter / cook side (Player 0).**\n"
            "You CANNOT use onion or dish dispensers. You may ONLY pick up objects already on "
            "shared counters, then put_onion_in_pot, fill_dish_with_soup, deliver_soup when applicable.\n"
            "**Startup rule:** if the scene says no onion on any counter, your plan must be wait(1) "
            "until your teammate places an onion on a counter. Never pickup_onion while counters lack onion.\n"
            "After you pick up an onion from a counter: put_onion_in_pot. "
            "When soup is ready and you hold a dish: fill_dish_with_soup then deliver_soup."
        ),
        1: (
            "**Forced cooperation — you are the supplier (Player 1).**\n"
            "You CAN reach onion and dish dispensers. Your teammate CANNOT — they only use counters.\n"
            "**Startup rule:** when counters have no onion, pickup_onion then place_obj_on_counter "
            "on an empty shared counter (hand off). Repeat until your teammate can pick up onions.\n"
            "Also place dishes on counters when soup is cooking or ready and counters lack a dish.\n"
            "Do NOT pickup_onion when an onion is already on a counter. "
            "Do NOT pickup_dish when a dish is already on a counter. "
            "When counters are stocked and pots need no more onions from you, wait(1) or help at pots on your side."
        ),
    },
    "counter_circuit": {
        0: (
            "Large kitchen with two pots and many counters. "
            "Supply onions to pots and use counters to relay items when paths are long. "
            "When a pot is not full and not cooking, prefer put_onion_in_pot over idle wait. "
            "When both pots cook, keep the second pot cycle going instead of standing still."
        ),
        1: (
            "Large kitchen with two pots and many counters. "
            "Own the serving loop when soup is ready: pickup_dish, fill_dish_with_soup, deliver_soup. "
            "Do NOT pickup_dish at game start while pots are empty — help supply onions first. "
            "If you hold a dish and soup is ready, fill then deliver; do not pickup_dish while hands are full."
        ),
    },
}


def format_layout_function_prompt(layout: str, agent_index: int) -> str:
    """Planner prefix: this player's job on this map (not a global role label)."""
    per_layout = LAYOUT_PLAYER_FUNCTIONS.get(layout or "")
    if not per_layout:
        return ""
    body = per_layout.get(int(agent_index))
    if not body:
        return ""
    return (
        f"### Your function on this map (Player {agent_index})\n"
        f"{body.strip()}\n\n"
    )


def should_use_layout_functions(
    *,
    layout: str,
    p0_algo: str,
    p1_algo: str,
    use_layout_functions: Optional[bool] = True,
) -> bool:
    """Layout functions are injected only for dual-ProAgent runs on known maps."""
    if p0_algo != "ProAgent" or p1_algo != "ProAgent":
        return False
    if use_layout_functions is False:
        return False
    return layout in LAYOUT_PLAYER_FUNCTIONS
