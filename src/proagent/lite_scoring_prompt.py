"""Minimal Planner prompt for --lite_scoring true.

Designed for dual ProAgent stability: short, single-turn, no dialog cache.
The lite prompt only contains:

  A. current player responsibility (per-layout function description)
  B. current real state summary (held + teammate + pots + counter)
  C. shortest scoring chain
  D. priority rules under the current state
  E. output format (single MLA)

It deliberately omits MLA_RULES_PROMPT, planner_feedback, skill memory,
belief revision, blackboard injection, and Explainer history.
"""

from __future__ import annotations

from typing import List, Optional

from proagent.layout_player_functions import LAYOUT_PLAYER_FUNCTIONS
from proagent.lite_scoring_controller import (
    lite_explain_hard_illegal,
)
from proagent.overcooked_action_types import MLAction, ml_action_to_executor_string
from proagent.overcooked_state_adapter import JointState, MultiPotStatus


SCORING_CHAIN = (
    "Shortest scoring chain (one delivery): "
    "pickup_onion -> put_onion_in_pot (x3 per pot) -> "
    "(pot cooks ~20 steps) -> pickup_dish -> fill_dish_with_soup -> deliver_soup."
)

_OUTPUT_MLAS = (
    "pickup_onion",
    "put_onion_in_pot",
    "pickup_dish",
    "fill_dish_with_soup",
    "deliver_soup",
    "place_obj_on_counter",
    "wait(1)",
)


def _held_phrase(held: str) -> str:
    return {
        "none": "nothing",
        "onion": "one onion",
        "dish": "one (empty) dish",
        "soup": "one dish with cooked soup",
    }.get(held, held or "unknown")


def _pot_summary(multi_pot: Optional[MultiPotStatus]) -> str:
    if multi_pot is None or multi_pot.num_pots == 0:
        return "Pots: state unknown."
    parts = []
    for slot in multi_pot.pots:
        if slot.is_ready:
            parts.append(f"Pot {slot.index}: READY (3 onions cooked)")
        elif slot.is_cooking:
            parts.append(f"Pot {slot.index}: cooking (3 onions)")
        else:
            parts.append(f"Pot {slot.index}: {slot.num_onions}/3 onions")
    return "Pots: " + "; ".join(parts) + "."


def _counter_summary(
    counter_has_onion: Optional[bool],
    counter_has_dish: Optional[bool],
) -> str:
    if counter_has_onion is None and counter_has_dish is None:
        return ""
    bits = []
    if counter_has_onion is True:
        bits.append("shared counter HAS onion")
    elif counter_has_onion is False:
        bits.append("shared counter has NO onion")
    if counter_has_dish is True:
        bits.append("shared counter HAS dish")
    elif counter_has_dish is False:
        bits.append("shared counter has NO dish")
    return ("Counter: " + ", ".join(bits) + ".") if bits else ""


def _generic_rules(agent_idx: int) -> str:
    return (
        f"You are <Player {agent_idx}>. Pick the FIRST rule that fits the current state.\n"
        "Priority 0 (ABSOLUTE): If you hold soup                        -> deliver_soup immediately.\n"
        "Priority 1 (ABSOLUTE): If you hold dish AND any pot is ready   -> fill_dish_with_soup immediately.\n"
        "Priority 2 (ABSOLUTE): If hands are empty AND any pot is ready -> pickup_dish immediately.\n"
        f"4. If you hold dish AND pot is cooking (not ready)             -> wait(1) or place_obj_on_counter.\n"
        f"5. If you hold onion AND any pot has <3 onions AND is not cooking/ready -> put_onion_in_pot.\n"
        f"6. If hands are empty AND any pot has <3 onions AND is not cooking/ready -> pickup_onion.\n"
        f"7. If hands are empty AND any pot is cooking (no ready pot)    -> pickup_dish.\n"
        f"8. Otherwise                                                   -> wait(1).\n"
        "pickup_onion and pickup_dish require EMPTY hands — never while holding anything.\n"
        "When any pot is READY, do NOT choose pickup_onion before pickup_dish/fill/deliver.\n"
        "NEVER pickup_onion when every pot is cooking/ready/full — pickup_dish or wait instead.\n"
        "fill_dish_with_soup only when pot is READY (not merely cooking).\n"
    )


def _layout_tactics(layout: str, agent_idx: int) -> str:
    """Extra per-layout tactical hints (old planner style, compact)."""
    tips = {
        "cramped_room": {
            0: (
                "Tactical focus:\n"
                "- Keep onion throughput high; avoid idle waits when a pot can still be filled.\n"
                "- If both pots are busy and you hold onion, place_obj_on_counter to avoid path blocking.\n"
            ),
            1: (
                "Tactical focus:\n"
                "- Own dish->fill->deliver when soup is ready.\n"
                "- If soup is not ready, help onion supply instead of over-picking dishes.\n"
            ),
        },
        "asymmetric_advantages": {
            0: (
                "Tactical focus:\n"
                "- Maintain at least one actively filling pot on your side.\n"
                "- Use counters for handoff when direct pathing is long or blocked.\n"
            ),
            1: (
                "Tactical focus:\n"
                "- Prioritize serving-ready soups from your reachable side.\n"
                "- If serving is not immediately available, backfill onion on your side.\n"
            ),
        },
        "coordination_ring": {
            0: (
                "Tactical focus:\n"
                "- Same as Player 1: any unfull pot -> put_onion_in_pot / pickup_onion first.\n"
                "- While one pot cooks, fill the other until 3/3 before dish prep.\n"
            ),
            1: (
                "Tactical focus:\n"
                "- Same as Player 0: any unfull pot -> put_onion_in_pot / pickup_onion first.\n"
                "- Pre-stage dish only when NO pot still needs onions.\n"
            ),
        },
        "counter_circuit": {
            0: (
                "Tactical focus:\n"
                "- Use counters as relay points; choose low-detour actions.\n"
                "- Keep pot fill cycles continuous to prevent long idle cooking gaps.\n"
            ),
            1: (
                "Tactical focus:\n"
                "- Run serving loop when soup is ready; otherwise support onion supply.\n"
                "- Do not tunnel on pickup_dish when pots are still far from READY.\n"
            ),
        },
    }
    return tips.get(layout, {}).get(agent_idx, "")


def _layout_role_block(layout: str, agent_idx: int) -> str:
    """Merge old per-layout role semantics with lite priority rules."""
    role = (LAYOUT_PLAYER_FUNCTIONS.get(layout) or {}).get(agent_idx, "")
    base_rules = _generic_rules(agent_idx)
    tactics = _layout_tactics(layout, agent_idx)
    if not role and not tactics:
        return base_rules
    parts = [
        f"You are <Player {agent_idx}> on {layout}.",
        "Map-specific role (binding):",
        role.strip() if role else "Use generic role policy for this map.",
        "",
        "Action priority policy (binding):",
        base_rules.strip(),
    ]
    if tactics:
        parts.extend(["", tactics.strip()])
    return "\n".join(parts) + "\n"


def _legality_block() -> str:
    return (
        "Hard preconditions (must match Allowed MLAs below):\n"
        "- pickup_onion / pickup_dish: empty hands only.\n"
        "- fill_dish_with_soup: hold dish AND at least one pot READY.\n"
        "- deliver_soup: hold soup.\n"
        "- put_onion_in_pot: hold onion AND a pot that accepts another onion.\n"
        "- place_obj_on_counter: must hold something.\n"
        "Common mistakes: pickup while holding dish; fill while pot only cooking.\n"
    )


def _allowed_actions_block(allowed: List[str]) -> str:
    if not allowed:
        return (
            "Allowed MLAs for THIS state: wait(1) only "
            "(no other action is physically possible right now)."
        )
    return (
        "Allowed MLAs for THIS state (pick EXACTLY ONE from this list only):\n"
        "  " + ", ".join(allowed) + ".\n"
        "Any other MLA is a hard error and will be rejected."
    )


_CR_COORD_BLOCK = (
    "### Teammate coordination (binding)\n"
    "If teammate plan shows pickup_onion and a pot still needs onions: do NOT duplicate "
    "pickup_onion — put_onion_in_pot, pickup from counter, or wait(1).\n"
    "Never duplicate pickup_dish / fill_dish_with_soup / deliver_soup with teammate.\n"
)

_CR_FILL_POT_GOAL = (
    "PRIMARY GOAL (Player 0 and Player 1 — identical):\n"
    "If ANY pot is NOT full (<3 onions, not cooking yet) that is your #1 job: "
    "finish filling pots before pre-staging dishes, counter relay, or idle wait.\n"
    "hold onion + pot can accept another onion  -> put_onion_in_pot immediately.\n"
    "empty hands + any pot still needs onions -> pickup_onion (counter first if HAS onion).\n"
    "Only when BOTH pots are full (cooking or ready) may you pre-stage a dish or buffer on counter.\n"
)


def _coordination_ring_rules(agent_idx: int) -> str:
    """Symmetric ring policy: fill any unfull pot first (both players)."""
    start_hint = (
        "You start nearer the pots — you can reach them first for put_onion_in_pot."
        if agent_idx == 0
        else "You start nearer onion/dish dispensers — fetch onions fast when pots are unfull."
    )
    return (
        f"You are <Player {agent_idx}> on coordination_ring.\n"
        "Map fact: ring kitchen; two pots on the right; shared counter for handoff "
        "(state: shared counter HAS/NO onion/dish).\n"
        f"{start_hint}\n"
        f"{_CR_FILL_POT_GOAL}\n"
        "Pick the FIRST rule that fits:\n"
        "Priority 0 (ABSOLUTE): If you hold soup                        -> deliver_soup immediately.\n"
        "Priority 1 (ABSOLUTE): If you hold dish AND any pot is ready   -> fill_dish_with_soup immediately.\n"
        "Priority 2 (ABSOLUTE): If empty AND any pot is ready            -> pickup_dish (counter if HAS dish).\n"
        "Priority 3 (FILL POTS): If you hold onion AND a pot accepts another onion -> put_onion_in_pot.\n"
        "Priority 4 (FILL POTS): If empty AND any pot needs onions (<3, not cooking) -> pickup_onion.\n"
        "Priority 5 (FILL POTS): If empty AND shared counter HAS onion AND a pot needs onions -> pickup_onion.\n"
        "6. If you hold dish AND no pot is ready AND NO pot needs onions -> place_obj_on_counter or wait(1).\n"
        "7. If you hold onion AND NO pot needs onions AND every pot is cooking (none ready) -> place_obj_on_counter.\n"
        "8. If empty AND NO pot needs onions AND a pot is cooking (no ready) AND counter has NO dish -> pickup_dish.\n"
        "9. Otherwise                                                   -> wait(1).\n"
        "When ANY pot is READY: NEVER pickup_onion — only pickup_dish / fill / deliver.\n"
        "NEVER pickup_dish / place_obj_on_counter while ANY pot still needs onions.\n"
    )


def _fc_p0_rules() -> str:
    return (
        "You are <Player 0> on forced_coordination.\n"
        "Map fact: you CANNOT reach the onion/dish dispensers. You depend on "
        "<Player 1> handing items off via the shared counter.\n"
        "Scoring fact: only Player 0 can complete the serving action at Serving (S).\n"
        "Pick the FIRST rule that fits:\n"
        "Priority 0 (ABSOLUTE): If you hold soup                        -> deliver_soup immediately.\n"
        "Priority 1 (ABSOLUTE): If you hold dish AND any pot is ready   -> fill_dish_with_soup immediately.\n"
        "Priority 2 (ABSOLUTE): If empty AND any pot is ready AND shared counter HAS dish -> pickup_dish immediately.\n"
        "3. If you hold onion                       -> put_onion_in_pot.\n"
        "4. If empty AND shared counter HAS onion   -> pickup_onion.\n"
        "5. If empty AND any pot is cooking (no ready pot) AND shared counter HAS dish -> pickup_dish.\n"
        "6. Otherwise                               -> wait(1).\n"
        "When pot is READY, never prioritize pickup_onion over pickup_dish/fill/deliver.\n"
        "NEVER pickup_onion or pickup_dish when the shared counter does not have it.\n"
    )


def _fc_p1_rules() -> str:
    return (
        "You are <Player 1> on forced_coordination.\n"
        "Map fact: you ARE the supplier — you can reach onion/dish dispensers, "
        "but you CANNOT reach pots or serving. Hand items off via the shared counter.\n"
        "Scoring fact: you support supply; Player 0 performs final serving.\n"
        "Pick the FIRST rule that fits:\n"
        "1. If you hold onion                       -> place_obj_on_counter (hand to Player 0).\n"
        "2. If you hold dish                        -> place_obj_on_counter.\n"
        "3. If you hold soup                        -> place_obj_on_counter.\n"
        "4. If empty AND shared counter has NO onion       -> pickup_onion.\n"
        "5. If empty AND a pot is cooking/ready AND counter has NO dish -> pickup_dish.\n"
        "6. Otherwise                               -> wait(1).\n"
        "Do NOT pickup_dish while pots are empty or barely filled — supply onions first.\n"
    )


def build_lite_scoring_prompt(
    layout: str,
    agent_idx: int,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
    timestep: Optional[int] = None,
    partner_plan_block: str = "",
    partner_message_block: str = "",
    stuck_hint: Optional[str] = None,
) -> str:
    """Build a compact, single-turn lite-scoring prompt."""
    layout_name = (layout or "").strip()
    is_fc = layout_name == "forced_coordination"
    is_cr = layout_name == "coordination_ring"

    # A. responsibility / D. priority rules (merged per the user's spec)
    if is_fc and agent_idx == 0:
        role_block = _fc_p0_rules()
    elif is_fc and agent_idx == 1:
        role_block = _fc_p1_rules()
    elif is_cr:
        role_block = _coordination_ring_rules(agent_idx)
    else:
        role_block = _layout_role_block(layout_name or "unknown_layout", agent_idx)

    # B. current real state summary
    ts_line = f"Scene {timestep}." if timestep is not None else ""
    state_lines = [
        ts_line,
        f"<Player {agent_idx}> (you) holds {_held_phrase(joint_state.self_held)}.",
        f"<Player {1 - agent_idx}> (teammate) holds {_held_phrase(joint_state.partner_held)}.",
        _pot_summary(multi_pot_state),
    ]
    counter_line = _counter_summary(counter_has_onion, counter_has_dish)
    if counter_line:
        state_lines.append(counter_line)
    state_block = "\n".join(line for line in state_lines if line)

    # E. output format
    output_block = (
        "Output EXACTLY ONE MLA from this set:\n"
        "  " + ", ".join(_OUTPUT_MLAS) + ".\n"
        f'Format (single line, nothing else):  Plan for Player {agent_idx}: "<mla>"\n'
        "Do NOT output analysis, JSON, or extra text."
    )

    sections = [
        "### Your role (binding)",
        role_block,
        "### Legality (binding)",
        _legality_block(),
        "### Current state",
        state_block,
    ]
    if is_cr:
        sections.append(_CR_COORD_BLOCK)
    if partner_plan_block.strip():
        sections.append(partner_plan_block.strip())
    if partner_message_block.strip():
        sections.append(partner_message_block.strip())
    if stuck_hint and stuck_hint.strip():
        sections.append(
            "### Previous action got stuck\n"
            f"Previous action got stuck:\n{stuck_hint.strip()}"
        )
    sections.extend([
        "### " + SCORING_CHAIN,
        "### Output",
        output_block,
    ])
    return "\n".join(sections)


def build_lite_planner_legal_retry(
    base_prompt: str,
    *,
    illegal_action: str,
    explanation: str,
) -> str:
    """One-shot repair when the first planner output violates hard preconditions."""
    return (
        base_prompt
        + "\n\n### Your previous choice was illegal\n"
        + f"You chose: {illegal_action}\n"
        + f"Why: {explanation}\n"
        + "Re-plan: pick exactly one MLA from the Allowed list above. "
        + "Output only the required one-line Plan.\n"
    )


def build_lite_retry_prompt(
    base_prompt: str,
    *,
    invalid_action: str,
    correction_reason: str,
    held_object: str,
) -> str:
    """Ask the lite Planner to repair one locally rejected MLA.

    This keeps lite mode single-step and avoids the verbose Explainer loop, but
    still lets the LLM use the rejection reason before hard fallback wins.
    """
    explanation = _invalid_action_explanation(invalid_action, held_object)
    return (
        base_prompt
        + "\n\n### Previous MLA was invalid\n"
        + f"You proposed: {invalid_action}.\n"
        + f"Why it was rejected: {explanation} ({correction_reason}).\n"
        + f"You currently hold: {_held_phrase(held_object)}.\n"
        + "Important legality reminders:\n"
        + "- pickup_onion and pickup_dish require empty hands.\n"
        + "- fill_dish_with_soup requires holding a dish and a ready pot.\n"
        + "- deliver_soup requires holding soup.\n"
        + "- put_onion_in_pot requires holding onion and a fillable pot.\n"
        + "- If you hold an unhelpful dish and no pot is ready, choose "
        + "place_obj_on_counter or wait(1), not pickup_onion.\n"
        + "Re-plan exactly one legal MLA now. Output only the required one-line Plan.\n"
    )


def build_lite_retry_prompt_from_state(
    base_prompt: str,
    *,
    proposed: MLAction,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    correction_reason: str,
) -> str:
    """Post-correction retry with state-aware explanation and allowed list."""
    illegal = ml_action_to_executor_string(proposed)
    explanation = lite_explain_hard_illegal(proposed, joint_state, multi_pot_state)
    return build_lite_retry_prompt(
        base_prompt,
        invalid_action=illegal,
        correction_reason=correction_reason,
        held_object=joint_state.self_held,
    ) + f"\nReminder: {explanation}\n"


def _invalid_action_explanation(invalid_action: str, held_object: str) -> str:
    if invalid_action in {"pickup_onion", "pickup_dish"} and held_object != "none":
        return f"{invalid_action} requires empty hands, but you are holding {_held_phrase(held_object)}"
    if invalid_action == "fill_dish_with_soup":
        return "fill_dish_with_soup requires holding a dish and a ready pot"
    if invalid_action == "deliver_soup":
        return "deliver_soup requires holding soup"
    if invalid_action == "put_onion_in_pot":
        return "put_onion_in_pot requires holding onion and a fillable pot"
    return "the action does not satisfy the current hard preconditions"
