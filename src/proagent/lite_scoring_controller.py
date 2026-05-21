"""Lite scoring mode: minimal MLA corrector + counter/pot helpers.

Goal: in dual ProAgent runs, guarantee at least one delivery in ~100 steps.

`lite_correct_action` only performs the smallest set of safety / scoring
corrections required so that the chain pickup_onion -> put_onion_in_pot ->
fill_dish_with_soup -> deliver_soup can complete. It deliberately avoids:

  * soft warnings
  * entropy communication
  * skill graph policy delta
  * planner_feedback corrections
  * multi-step planner replanning

It also implements:

  * FC P0 empty + no counter onion        -> WAIT
  * Empty + PICKUP_DISH while pots almost empty -> WAIT (early-dish block)
  * proposed action hard-illegal           -> nearest scoring step
  * otherwise                              -> accept proposed
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

from proagent.overcooked_action_types import MLAction, ml_action_to_executor_string
from proagent.overcooked_state_adapter import JointState, MultiPotStatus

_ALL_SCORING_ACTIONS: Tuple[MLAction, ...] = (
    MLAction.PICKUP_ONION,
    MLAction.PUT_ONION_IN_POT,
    MLAction.PICKUP_DISH,
    MLAction.FILL_SOUP,
    MLAction.DELIVER_SOUP,
    MLAction.PLACE_OBJ_ON_COUNTER,
    MLAction.WAIT,
)


# ---------------------------------------------------------------------------
# pot helpers
# ---------------------------------------------------------------------------


def _any_pot_ready(multi_pot: MultiPotStatus) -> bool:
    return bool(multi_pot and multi_pot.num_ready > 0)


def _any_pot_cooking(multi_pot: MultiPotStatus) -> bool:
    return bool(multi_pot and multi_pot.num_cooking > 0)


def _any_pot_fillable(multi_pot: MultiPotStatus) -> bool:
    """A pot that can still accept another onion (empty or partial)."""
    if not multi_pot or not multi_pot.pots:
        return False
    for p in multi_pot.pots:
        if not p.is_cooking and not p.is_ready and p.num_onions < 3:
            return True
    return False


def _max_pot_onions(multi_pot: MultiPotStatus) -> int:
    if not multi_pot or not multi_pot.pots:
        return 0
    best = 0
    for p in multi_pot.pots:
        if p.is_cooking or p.is_ready:
            best = max(best, 3)
        else:
            best = max(best, p.num_onions)
    return best


# ---------------------------------------------------------------------------
# nearest safe scoring step (used when proposed is hard illegal or UNKNOWN)
# ---------------------------------------------------------------------------


def _nearest_scoring_action(
    joint: JointState,
    multi_pot: MultiPotStatus,
    layout: str,
    agent_idx: int,
    counter_has_onion: Optional[bool],
    counter_has_dish: Optional[bool],
) -> MLAction:
    held = joint.self_held
    is_fc = (layout or "") == "forced_coordination"

    if held == "soup":
        return MLAction.DELIVER_SOUP
    if held == "dish":
        if _any_pot_ready(multi_pot):
            return MLAction.FILL_SOUP
        if is_fc and agent_idx == 1:
            return MLAction.PLACE_OBJ_ON_COUNTER
        return MLAction.WAIT
    if held == "onion":
        if is_fc and agent_idx == 1:
            return MLAction.PLACE_OBJ_ON_COUNTER
        if _any_pot_fillable(multi_pot):
            return MLAction.PUT_ONION_IN_POT
        return MLAction.PLACE_OBJ_ON_COUNTER
    # hands empty
    if is_fc and agent_idx == 0:
        if counter_has_onion is True:
            return MLAction.PICKUP_ONION
        if (
            (_any_pot_ready(multi_pot) or _any_pot_cooking(multi_pot))
            and counter_has_dish is True
        ):
            return MLAction.PICKUP_DISH
        return MLAction.WAIT
    if is_fc and agent_idx == 1:
        if counter_has_onion is False:
            return MLAction.PICKUP_ONION
        if (
            (_any_pot_ready(multi_pot) or _any_pot_cooking(multi_pot))
            and counter_has_dish is False
        ):
            return MLAction.PICKUP_DISH
        return MLAction.WAIT
    if _any_pot_fillable(multi_pot):
        return MLAction.PICKUP_ONION
    if _any_pot_ready(multi_pot) or _any_pot_cooking(multi_pot):
        return MLAction.PICKUP_DISH
    return MLAction.WAIT


# ---------------------------------------------------------------------------
# shared legality (Planner allowed-list + hard-error retry + corrector)
# ---------------------------------------------------------------------------


def lite_is_hard_illegal(
    action: MLAction,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    layout: str,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> bool:
    """True when the action can never execute (physical / precondition violation)."""
    held = joint_state.self_held
    is_fc = (layout or "") == "forced_coordination"

    if action in (MLAction.UNKNOWN,):
        return True
    if action == MLAction.DELIVER_SOUP and held != "soup":
        return True
    if action == MLAction.FILL_SOUP and (
        held != "dish" or not _any_pot_ready(multi_pot_state)
    ):
        return True
    if action == MLAction.PUT_ONION_IN_POT and (
        held != "onion" or not _any_pot_fillable(multi_pot_state)
    ):
        return True
    if action in (MLAction.PICKUP_ONION, MLAction.PICKUP_DISH) and held != "none":
        return True
    if action == MLAction.PLACE_OBJ_ON_COUNTER and held == "none":
        return True
    if is_fc and agent_idx == 0 and held == "none":
        if action == MLAction.PICKUP_ONION and counter_has_onion is False:
            return True
        if action == MLAction.PICKUP_DISH and counter_has_dish is False:
            return True
    if is_fc and agent_idx == 1:
        # FC supplier cannot directly use pots/serving; handoff via counters.
        if action in (
            MLAction.PUT_ONION_IN_POT,
            MLAction.FILL_SOUP,
            MLAction.DELIVER_SOUP,
        ):
            return True
    return False


def lite_legal_actions(
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    layout: str,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> List[MLAction]:
    """MLAs that satisfy hard preconditions in the current state."""
    return [
        action
        for action in _ALL_SCORING_ACTIONS
        if not lite_is_hard_illegal(
            action,
            joint_state,
            multi_pot_state,
            layout,
            agent_idx,
            counter_has_onion=counter_has_onion,
            counter_has_dish=counter_has_dish,
        )
    ]


def lite_legal_action_strings(
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    layout: str,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> List[str]:
    return [
        ml_action_to_executor_string(action)
        for action in lite_legal_actions(
            joint_state,
            multi_pot_state,
            layout,
            agent_idx,
            counter_has_onion=counter_has_onion,
            counter_has_dish=counter_has_dish,
        )
    ]


def lite_explain_hard_illegal(
    action: MLAction,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
) -> str:
    """Human-readable reason for planner retry prompts."""
    held = joint_state.self_held
    name = ml_action_to_executor_string(action)
    if action in (MLAction.PICKUP_ONION, MLAction.PICKUP_DISH) and held != "none":
        return f"{name} requires empty hands (you hold {held})"
    if action == MLAction.FILL_SOUP:
        if held != "dish":
            return f"{name} requires holding a dish (you hold {held})"
        if not _any_pot_ready(multi_pot_state):
            return f"{name} requires a READY pot (cooking does not count)"
    if action == MLAction.DELIVER_SOUP and held != "soup":
        return f"{name} requires holding soup (you hold {held})"
    if action == MLAction.PUT_ONION_IN_POT:
        if held != "onion":
            return f"{name} requires holding onion (you hold {held})"
        if not _any_pot_fillable(multi_pot_state):
            return "no pot can accept another onion right now"
    if action == MLAction.PLACE_OBJ_ON_COUNTER and held == "none":
        return f"{name} requires holding something (hands empty)"
    return f"{name} is not legal in the current state"


# ---------------------------------------------------------------------------
# main corrector
# ---------------------------------------------------------------------------


def lite_correct_action(
    proposed_action: MLAction,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    layout: str,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> Tuple[MLAction, Optional[str]]:
    """Apply the minimum correction needed for stable scoring.

    Returns ``(final_action, reason)``. ``reason`` is None when the proposed
    action is accepted unchanged.
    """
    held = joint_state.self_held
    is_fc = (layout or "") == "forced_coordination"
    is_cr = (layout or "") == "coordination_ring"

    # --- Forced scoring overrides (chain integrity) ---
    if held == "soup":
        if proposed_action != MLAction.DELIVER_SOUP:
            return MLAction.DELIVER_SOUP, "force_deliver_holding_soup"
        return proposed_action, None

    if held == "dish" and _any_pot_ready(multi_pot_state):
        if proposed_action != MLAction.FILL_SOUP:
            return MLAction.FILL_SOUP, "force_fill_dish_pot_ready"
        return proposed_action, None

    if (
        held == "dish"
        and _any_pot_cooking(multi_pot_state)
        and not _any_pot_ready(multi_pot_state)
    ):
        if proposed_action == MLAction.FILL_SOUP:
            return MLAction.WAIT, "lite_fill_blocked_pot_cooking"
        if is_cr and _any_pot_fillable(multi_pot_state):
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "cr_dish_down_to_fill_pots"
            return proposed_action, None
        if proposed_action not in (MLAction.WAIT, MLAction.PLACE_OBJ_ON_COUNTER):
            return MLAction.WAIT, "lite_dish_while_pot_cooking"
        return proposed_action, None

    if held == "onion" and _any_pot_fillable(multi_pot_state):
        if is_fc and agent_idx == 1:
            # P1 supplier never owns a pot directly; hand off via counter
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "fc_p1_handoff_onion"
            return proposed_action, None
        if proposed_action != MLAction.PUT_ONION_IN_POT:
            return MLAction.PUT_ONION_IN_POT, "force_put_onion_pot_fillable"
        return proposed_action, None

    if (
        is_cr
        and held == "onion"
        and not _any_pot_fillable(multi_pot_state)
        and _any_pot_cooking(multi_pot_state)
        and not _any_pot_ready(multi_pot_state)
    ):
        if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
            return MLAction.PLACE_OBJ_ON_COUNTER, "cr_onion_buffer_both_cooking"
        return proposed_action, None

    # --- Forced coordination: P0 must not pickup_* when counter is empty ---
    if is_fc and agent_idx == 0 and held == "none":
        if proposed_action == MLAction.PICKUP_ONION and counter_has_onion is False:
            return MLAction.WAIT, "fc_p0_no_counter_onion"
        if proposed_action == MLAction.PICKUP_DISH and counter_has_dish is False:
            return MLAction.WAIT, "fc_p0_no_counter_dish"

    # --- coordination_ring: READY pot must trigger dish chain, not more onions ---
    if (
        is_cr
        and held == "none"
        and proposed_action == MLAction.PICKUP_ONION
        and _any_pot_ready(multi_pot_state)
    ):
        return MLAction.PICKUP_DISH, "cr_ready_pickup_onion_to_dish"

    # --- Redundant pickup_onion: no pot can accept another onion right now.
    # Without this guard, GPT often loops pickup_onion -> place_on_counter when
    # all pots are cooking/ready, and never reaches pickup_dish/deliver.
    if (
        held == "none"
        and proposed_action == MLAction.PICKUP_ONION
        and not _any_pot_fillable(multi_pot_state)
    ):
        if is_fc and agent_idx == 0:
            # In FC, trust planner choices here; do not hard-redirect pickup_onion.
            return proposed_action, None
        if _any_pot_ready(multi_pot_state):
            return MLAction.PICKUP_DISH, "lite_pickup_onion_redirected_to_dish"
        if is_cr and _any_pot_cooking(multi_pot_state):
            return MLAction.PICKUP_DISH, "lite_pickup_onion_redirected_to_dish"
        if _any_pot_cooking(multi_pot_state):
            return MLAction.PICKUP_DISH, "lite_pickup_onion_redirected_to_dish"
        return MLAction.WAIT, "lite_pickup_onion_no_use"

    # --- coordination_ring: never grab dish while any pot still needs onions ---
    if (
        is_cr
        and held == "none"
        and proposed_action == MLAction.PICKUP_DISH
        and not _any_pot_ready(multi_pot_state)
        and _any_pot_fillable(multi_pot_state)
    ):
        return MLAction.PICKUP_ONION, "cr_fill_pot_before_dish"

    # --- Early dish pickup block (requirement 7) ---
    if (
        held == "none"
        and proposed_action == MLAction.PICKUP_DISH
        and not _any_pot_ready(multi_pot_state)
        and not _any_pot_cooking(multi_pot_state)
        and _max_pot_onions(multi_pot_state) < 2
    ):
        return MLAction.WAIT, "lite_early_dish_pickup_blocked"

    if lite_is_hard_illegal(
        proposed_action,
        joint_state,
        multi_pot_state,
        layout,
        agent_idx,
        counter_has_onion=counter_has_onion,
        counter_has_dish=counter_has_dish,
    ):
        fallback = _nearest_scoring_action(
            joint_state,
            multi_pot_state,
            layout or "",
            agent_idx,
            counter_has_onion,
            counter_has_dish,
        )
        if fallback == proposed_action:
            # Cannot improve; default to WAIT to avoid Explainer loop.
            return MLAction.WAIT, "lite_illegal_fallback_wait"
        return fallback, "lite_illegal_fallback"

    return proposed_action, None


# ---------------------------------------------------------------------------
# Counter supply helper (used by ProAgent.action to keep ctx.counter_has_onion fresh)
# ---------------------------------------------------------------------------


def compute_counter_supply(state: Any, mdp: Any, mlam: Any, agent_idx: int) -> dict:
    """Return ``{counter_has_onion, counter_has_dish, intersect_count}``.

    Falls back to ``False`` when overcooked search helpers are unavailable so
    that callers never hit None comparisons.
    """
    try:
        from overcooked_ai_py.planning.search import (
            get_intersect_counter,
            query_counter_states,
        )
    except Exception:
        return {
            "counter_has_onion": False,
            "counter_has_dish": False,
            "intersect_count": 0,
        }

    try:
        intersect = get_intersect_counter(
            state.players_pos_and_or[agent_idx],
            state.players_pos_and_or[1 - agent_idx],
            mdp,
            mlam,
        )
        cs = query_counter_states(mdp, state)
    except Exception:
        return {
            "counter_has_onion": False,
            "counter_has_dish": False,
            "intersect_count": 0,
        }

    has_o = False
    has_d = False
    for pos in intersect:
        obj = cs.get(pos, " ")
        if obj == "onion":
            has_o = True
        elif obj == "dish":
            has_d = True
    return {
        "counter_has_onion": has_o,
        "counter_has_dish": has_d,
        "intersect_count": len(intersect),
    }
