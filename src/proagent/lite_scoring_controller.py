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

# When a cooking pot has this many steps (or fewer) left, lite may prefetch dish.
LITE_NEAR_READY_STEPS = 5

# FC shared counter: cap dishes so at least one tile can hand off onions.
FC_COUNTER_MAX_DISHES = 2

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


def _any_pot_cooking_soon(
    multi_pot: MultiPotStatus, *, threshold: int = LITE_NEAR_READY_STEPS
) -> bool:
    """Cooking pot at or below threshold, or cooking with unknown remaining steps."""
    if not multi_pot or not multi_pot.pots:
        return False
    for p in multi_pot.pots:
        if not p.is_cooking:
            continue
        if p.cook_steps_remaining is None:
            return True
        if p.cook_steps_remaining <= threshold:
            return True
    return False


def _any_pot_near_ready(
    multi_pot: MultiPotStatus, *, threshold: int = LITE_NEAR_READY_STEPS
) -> bool:
    if not multi_pot or not multi_pot.pots:
        return False
    for p in multi_pot.pots:
        if not p.is_cooking:
            continue
        if p.cook_steps_remaining is None:
            continue
        if p.cook_steps_remaining <= threshold:
            return True
    return False


def _fc_counter_at_dish_cap(counter_dish_count: Optional[int]) -> bool:
    return (
        counter_dish_count is not None
        and counter_dish_count >= FC_COUNTER_MAX_DISHES
    )


def _fc_reserve_onion_counter_slot(
    counter_dish_count: Optional[int],
    counter_has_onion: Optional[bool],
    multi_pot: MultiPotStatus,
) -> bool:
    """True when another dish on counter would block onion handoff to P0."""
    if counter_has_onion is True:
        return False
    if not _any_pot_fillable(multi_pot):
        return False
    if counter_dish_count is None:
        return False
    return counter_dish_count >= 1


def _fc_p1_block_more_dishes(
    counter_dish_count: Optional[int],
    counter_has_onion: Optional[bool],
    multi_pot: MultiPotStatus,
    *,
    pot_ready: bool = False,
) -> bool:
    if _fc_counter_at_dish_cap(counter_dish_count):
        return True
    if pot_ready:
        return False
    return _fc_reserve_onion_counter_slot(
        counter_dish_count, counter_has_onion, multi_pot
    )


def _agent_can_deliver_soup(layout: str, agent_idx: int) -> bool:
    """Whether this player may run fill/deliver (not supplier-only roles)."""
    if layout == "forced_coordination" and agent_idx == 1:
        return False
    if layout == "counter_circuit" and agent_idx == 0:
        return False
    return True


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


def _pickup_dish_legal_when_ready(
    joint: JointState,
    multi_pot: MultiPotStatus,
    layout: str,
    agent_idx: int,
    counter_has_onion: Optional[bool],
    counter_has_dish: Optional[bool],
) -> bool:
    """Whether pickup_dish is a legal scoring step while at least one pot is READY."""
    if not _any_pot_ready(multi_pot):
        return False
    return MLAction.PICKUP_DISH in lite_legal_actions(
        joint,
        multi_pot,
        layout,
        agent_idx,
        counter_has_onion=counter_has_onion,
        counter_has_dish=counter_has_dish,
    )


def _layout_scoring_pickup_dish_when_ready(
    proposed_action: MLAction,
    joint: JointState,
    multi_pot: MultiPotStatus,
    layout: str,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
) -> Optional[Tuple[MLAction, str]]:
    """
    Per-layout rule: never idle or fetch onions while soup is READY and dish pickup
    is legal. Applies to coordination_ring, counter_circuit, cramped_room, etc.
    Forced_coordination uses the same rule where pickup_dish is legal (P0 with
    counter dish, P1 supplier staging dish).
    On counter_circuit only Player 1 runs the READY dish chain; Player 0 supplies.
    """
    if (layout or "") == "counter_circuit" and agent_idx == 0:
        return None
    if joint.self_held != "none" or not _any_pot_ready(multi_pot):
        return None
    if not _pickup_dish_legal_when_ready(
        joint,
        multi_pot,
        layout,
        agent_idx,
        counter_has_onion,
        counter_has_dish,
    ):
        return None
    if proposed_action == MLAction.PICKUP_DISH:
        return None
    blocking = (
        MLAction.WAIT,
        MLAction.PICKUP_ONION,
        MLAction.PLACE_OBJ_ON_COUNTER,
    )
    if proposed_action not in blocking:
        return None
    tag = (layout or "default").replace("-", "_")
    return MLAction.PICKUP_DISH, f"{tag}_ready_force_pickup_dish"


def _cc_p1_ready_scoring_override(
    proposed_action: MLAction,
    *,
    held: str,
    multi_pot: MultiPotStatus,
    counter_has_dish: Optional[bool],
) -> Optional[Tuple[MLAction, str]]:
    """counter_circuit P1: when soup is READY, only the dish->fill->deliver chain."""
    if not _any_pot_ready(multi_pot):
        return None
    if held == "dish":
        if proposed_action != MLAction.FILL_SOUP:
            return MLAction.FILL_SOUP, "cc_p1_ready_force_fill"
        return None
    if held != "none":
        return None
    scoring = (MLAction.PICKUP_DISH, MLAction.FILL_SOUP, MLAction.DELIVER_SOUP)
    if proposed_action in scoring:
        return None
    if counter_has_dish is True and proposed_action == MLAction.PICKUP_ONION:
        return MLAction.PICKUP_DISH, "cc_p1_ready_pickup_counter_dish"
    return MLAction.PICKUP_DISH, "cc_p1_ready_force_pickup_dish"


def _cc_p0_ready_supply_override(
    proposed_action: MLAction,
    *,
    held: str,
    multi_pot: MultiPotStatus,
) -> Optional[Tuple[MLAction, str]]:
    """counter_circuit P0: when soup is READY, supply next pot — never steal dish chain."""
    if not _any_pot_ready(multi_pot):
        return None
    if held == "soup":
        return None
    if held == "dish":
        if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
            return MLAction.PLACE_OBJ_ON_COUNTER, "cc_p0_stage_dish_for_p1"
        return None
    if held == "onion":
        if _any_pot_fillable(multi_pot):
            if proposed_action != MLAction.PUT_ONION_IN_POT:
                return MLAction.PUT_ONION_IN_POT, "cc_p0_ready_put_onion_next_pot"
            return None
        if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
            return MLAction.PLACE_OBJ_ON_COUNTER, "cc_p0_stage_onion_while_p1_scores"
        return None
    if held != "none":
        return None
    blocked = (
        MLAction.PICKUP_DISH,
        MLAction.FILL_SOUP,
        MLAction.DELIVER_SOUP,
        MLAction.WAIT,
        MLAction.PLACE_OBJ_ON_COUNTER,
    )
    if proposed_action in blocked or proposed_action == MLAction.PICKUP_ONION:
        if _any_pot_fillable(multi_pot):
            return MLAction.PICKUP_ONION, "cc_p0_ready_supply_next_pot"
        return MLAction.PICKUP_ONION, "cc_p0_ready_prefetch_onion"
    return None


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
    counter_dish_count: Optional[int] = None,
) -> MLAction:
    held = joint.self_held
    is_fc = (layout or "") == "forced_coordination"
    is_cc = (layout or "") == "counter_circuit"

    if held == "soup":
        return MLAction.DELIVER_SOUP
    if held == "dish":
        if _any_pot_ready(multi_pot):
            if is_fc and agent_idx == 1:
                if not _fc_counter_at_dish_cap(counter_dish_count) and counter_has_dish is not True:
                    return MLAction.PLACE_OBJ_ON_COUNTER
                return MLAction.WAIT
            if is_cc and agent_idx == 0:
                return MLAction.PLACE_OBJ_ON_COUNTER
            return MLAction.FILL_SOUP
        if is_fc and agent_idx == 1:
            if not _fc_p1_block_more_dishes(
                counter_dish_count,
                counter_has_onion,
                multi_pot,
            ):
                return MLAction.PLACE_OBJ_ON_COUNTER
            return MLAction.WAIT
        if is_cc and agent_idx == 0:
            return MLAction.PLACE_OBJ_ON_COUNTER
        return MLAction.WAIT
    if held == "onion":
        if is_fc and agent_idx == 1:
            return MLAction.PLACE_OBJ_ON_COUNTER
        if _any_pot_fillable(multi_pot):
            return MLAction.PUT_ONION_IN_POT
        return MLAction.PLACE_OBJ_ON_COUNTER
    # hands empty
    if is_cc and agent_idx == 0:
        if _any_pot_fillable(multi_pot):
            return MLAction.PICKUP_ONION
        if _any_pot_ready(multi_pot):
            return MLAction.WAIT
        if _any_pot_cooking(multi_pot):
            return MLAction.PICKUP_ONION
        return MLAction.WAIT
    if is_cc and agent_idx == 1:
        if _any_pot_ready(multi_pot):
            return MLAction.PICKUP_DISH
        if _any_pot_fillable(multi_pot):
            return MLAction.PICKUP_ONION
        if _any_pot_cooking(multi_pot):
            return MLAction.PICKUP_DISH
        return MLAction.WAIT
    if is_fc and agent_idx == 0:
        if counter_has_onion is True and _any_pot_fillable(multi_pot):
            return MLAction.PICKUP_ONION
        if counter_has_onion is True:
            return MLAction.PICKUP_ONION
        if _any_pot_ready(multi_pot) and counter_has_dish is True:
            return MLAction.PICKUP_DISH
        return MLAction.WAIT
    if is_fc and agent_idx == 1:
        if counter_has_onion is False:
            return MLAction.PICKUP_ONION
        if not _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot,
            pot_ready=_any_pot_ready(multi_pot),
        ):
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
    counter_dish_count: Optional[int] = None,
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
    if action == MLAction.PLACE_OBJ_ON_COUNTER and held in ("none", "soup"):
        return True
    if action in (MLAction.PICKUP_ONION, MLAction.PICKUP_DISH, MLAction.PUT_ONION_IN_POT) and held == "soup":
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
        if action == MLAction.PICKUP_DISH and _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
            pot_ready=_any_pot_ready(multi_pot_state),
        ):
            return True
        if (
            action == MLAction.PLACE_OBJ_ON_COUNTER
            and held == "dish"
            and _fc_p1_block_more_dishes(
                counter_dish_count,
                counter_has_onion,
                multi_pot_state,
                pot_ready=_any_pot_ready(multi_pot_state),
            )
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
    counter_dish_count: Optional[int] = None,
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
            counter_dish_count=counter_dish_count,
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
    if action == MLAction.PLACE_OBJ_ON_COUNTER:
        if held == "none":
            return f"{name} requires holding something (hands empty)"
        if held == "soup":
            return f"{name} is illegal while holding soup — use deliver_soup"
    if action in (MLAction.PICKUP_ONION, MLAction.PICKUP_DISH) and held == "soup":
        return f"{name} requires empty hands (you hold soup — deliver first)"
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
    counter_dish_count: Optional[int] = None,
) -> Tuple[MLAction, Optional[str]]:
    """Apply the minimum correction needed for stable scoring.

    Returns ``(final_action, reason)``. ``reason`` is None when the proposed
    action is accepted unchanged.
    """
    held = joint_state.self_held
    is_fc = (layout or "") == "forced_coordination"
    is_cr = (layout or "") == "coordination_ring"
    is_cc = (layout or "") == "counter_circuit"

    # --- Forced scoring overrides (chain integrity) ---
    if held == "soup":
        if proposed_action != MLAction.DELIVER_SOUP:
            return MLAction.DELIVER_SOUP, "force_deliver_holding_soup"
        return proposed_action, None

    if held == "dish" and _any_pot_ready(multi_pot_state):
        if is_cc and agent_idx == 0:
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "cc_p0_stage_dish_for_p1"
            return proposed_action, None
        if is_fc and agent_idx == 1:
            if _fc_counter_at_dish_cap(counter_dish_count):
                if proposed_action != MLAction.WAIT:
                    return MLAction.WAIT, "fc_p1_counter_dish_cap"
                return proposed_action, None
            if counter_has_dish is True:
                if proposed_action != MLAction.WAIT:
                    return MLAction.WAIT, "fc_p1_dish_already_on_counter"
                return proposed_action, None
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "fc_p1_handoff_dish_when_ready"
            return proposed_action, None
        if proposed_action != MLAction.FILL_SOUP:
            return MLAction.FILL_SOUP, "force_fill_dish_pot_ready"
        return proposed_action, None

    if is_cc:
        if agent_idx == 1:
            cc1 = _cc_p1_ready_scoring_override(
                proposed_action,
                held=held,
                multi_pot=multi_pot_state,
                counter_has_dish=counter_has_dish,
            )
            if cc1 is not None:
                return cc1
        if agent_idx == 0:
            cc0 = _cc_p0_ready_supply_override(
                proposed_action,
                held=held,
                multi_pot=multi_pot_state,
            )
            if cc0 is not None:
                return cc0

    if (
        held == "dish"
        and _any_pot_cooking(multi_pot_state)
        and not _any_pot_ready(multi_pot_state)
    ):
        if proposed_action == MLAction.FILL_SOUP:
            return MLAction.WAIT, "lite_fill_blocked_pot_cooking"
        if (
            _any_pot_cooking_soon(multi_pot_state)
            and _agent_can_deliver_soup(layout or "", agent_idx)
            and not is_fc
            and not is_cc
        ):
            if proposed_action != MLAction.WAIT:
                return MLAction.WAIT, "lite_hold_dish_near_ready_pot"
            return proposed_action, None
        if is_fc and agent_idx == 0:
            if proposed_action in (
                MLAction.PLACE_OBJ_ON_COUNTER,
                MLAction.PICKUP_DISH,
                MLAction.PICKUP_ONION,
            ):
                return MLAction.WAIT, "fc_p0_hold_dish_until_ready"
            if proposed_action != MLAction.WAIT:
                return MLAction.WAIT, "fc_p0_hold_dish_until_ready"
            return proposed_action, None
        if is_cc and agent_idx == 1:
            if proposed_action in (MLAction.PLACE_OBJ_ON_COUNTER, MLAction.PICKUP_DISH):
                return MLAction.WAIT, "cc_p1_hold_dish_until_ready"
            if proposed_action not in (MLAction.WAIT,):
                return MLAction.WAIT, "cc_p1_hold_dish_until_ready"
            return proposed_action, None
        if is_cr and _any_pot_fillable(multi_pot_state):
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "cr_dish_down_to_fill_pots"
            return proposed_action, None
        if proposed_action not in (MLAction.WAIT, MLAction.PLACE_OBJ_ON_COUNTER):
            return MLAction.WAIT, "lite_dish_while_pot_cooking"
        return proposed_action, None

    if is_fc and agent_idx == 1 and held == "dish":
        if proposed_action == MLAction.PLACE_OBJ_ON_COUNTER and _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
        ):
            return MLAction.WAIT, "fc_p1_reserve_onion_slot"
        if proposed_action == MLAction.PICKUP_DISH and _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
        ):
            return MLAction.WAIT, "fc_p1_counter_dish_cap"

    # --- FC P0: free hands for dish chain (stage onion on counter first) ---
    if (
        is_fc
        and agent_idx == 0
        and held == "onion"
        and (
            _any_pot_ready(multi_pot_state)
            or _any_pot_cooking_soon(multi_pot_state)
        )
    ):
        if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
            return MLAction.PLACE_OBJ_ON_COUNTER, "fc_p0_stage_onion_before_dish_chain"
        return proposed_action, None

    if held == "onion" and _any_pot_fillable(multi_pot_state):
        if is_fc and agent_idx == 1:
            # P1 supplier never owns a pot directly; hand off via counter
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "fc_p1_handoff_onion"
            return proposed_action, None
        if (
            is_cc
            and agent_idx == 0
            and _any_pot_ready(multi_pot_state)
            and not _any_pot_fillable(multi_pot_state)
        ):
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "cc_p0_stage_onion_while_p1_scores"
            return proposed_action, None
        if _any_pot_ready(multi_pot_state) and not is_fc and not is_cc:
            if proposed_action != MLAction.PLACE_OBJ_ON_COUNTER:
                return MLAction.PLACE_OBJ_ON_COUNTER, "ready_onion_stage_for_dish_chain"
        elif proposed_action != MLAction.PUT_ONION_IN_POT:
            return MLAction.PUT_ONION_IN_POT, "force_put_onion_pot_fillable"
        return proposed_action, None

    if (
        is_fc
        and agent_idx == 0
        and held == "none"
        and _any_pot_ready(multi_pot_state)
    ):
        if proposed_action in (
            MLAction.PICKUP_ONION,
            MLAction.WAIT,
            MLAction.PLACE_OBJ_ON_COUNTER,
        ):
            if counter_has_dish is True:
                return MLAction.PICKUP_DISH, "fc_p0_ready_pickup_dish_not_onion"
            return MLAction.WAIT, "fc_p0_ready_wait_for_counter_dish"

    ready_dish = _layout_scoring_pickup_dish_when_ready(
        proposed_action,
        joint_state,
        multi_pot_state,
        layout or "",
        agent_idx,
        counter_has_onion=counter_has_onion,
        counter_has_dish=counter_has_dish,
    )
    if ready_dish is not None:
        return ready_dish

    if (
        is_cc
        and agent_idx == 0
        and held == "none"
        and _any_pot_ready(multi_pot_state)
        and _any_pot_fillable(multi_pot_state)
        and proposed_action in (MLAction.WAIT, MLAction.PICKUP_DISH)
    ):
        return MLAction.PICKUP_ONION, "cc_p0_ready_supply_next_pot"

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

    # --- FC P1: stage dish from dispenser while any pot cooks (P0 cannot) ---
    if (
        is_fc
        and agent_idx == 1
        and held == "none"
        and counter_has_dish is not True
        and (_any_pot_cooking(multi_pot_state) or _any_pot_ready(multi_pot_state))
        and proposed_action in (MLAction.WAIT, MLAction.PLACE_OBJ_ON_COUNTER)
    ):
        if not _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
            pot_ready=_any_pot_ready(multi_pot_state),
        ):
            return MLAction.PICKUP_DISH, "fc_p1_supply_dish_for_cooking_pot"

    if (
        is_fc
        and agent_idx == 1
        and held == "none"
        and proposed_action == MLAction.PICKUP_ONION
        and counter_has_onion is True
        and (_any_pot_cooking(multi_pot_state) or _any_pot_ready(multi_pot_state))
        and counter_has_dish is not True
    ):
        if not _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
            pot_ready=_any_pot_ready(multi_pot_state),
        ):
            return MLAction.PICKUP_DISH, "fc_p1_counter_onion_for_p0_fetch_dish"

    # --- Forced coordination: P1 must not flood counter with dishes ---
    if (
        is_fc
        and agent_idx == 1
        and held == "none"
        and proposed_action == MLAction.PICKUP_DISH
        and _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot_state,
            pot_ready=_any_pot_ready(multi_pot_state),
        )
    ):
        if counter_has_onion is False:
            return MLAction.PICKUP_ONION, "fc_p1_supply_onion_not_dish"
        return MLAction.WAIT, "fc_p1_counter_dish_cap"

    # --- Forced coordination: P0 must not pickup_* when counter is empty ---
    if is_fc and agent_idx == 0 and held == "none":
        if proposed_action == MLAction.PICKUP_ONION and counter_has_onion is False:
            return MLAction.WAIT, "fc_p0_no_counter_onion"
        if proposed_action == MLAction.PICKUP_DISH and counter_has_dish is False:
            return MLAction.WAIT, "fc_p0_no_counter_dish"
        if not _any_pot_ready(multi_pot_state):
            if (
                counter_has_dish is True
                and _any_pot_near_ready(multi_pot_state)
                and proposed_action in (MLAction.WAIT, MLAction.PICKUP_ONION)
            ): 
                return MLAction.PICKUP_DISH, "fc_p0_prefetch_dish_near_ready"
            if proposed_action == MLAction.PICKUP_DISH:
                if _any_pot_fillable(multi_pot_state) and counter_has_onion is True:
                    return MLAction.PICKUP_ONION, "fc_p0_supply_fillable_pot_before_dish"
                if counter_has_dish is True:
                    return MLAction.WAIT, "fc_p0_dish_already_on_counter"

    if (
        held == "none"
        and _agent_can_deliver_soup(layout or "", agent_idx)
        and _any_pot_cooking(multi_pot_state)
        and not _any_pot_ready(multi_pot_state)
        and _any_pot_cooking_soon(multi_pot_state)
        and proposed_action in (
            MLAction.WAIT,
            MLAction.PICKUP_ONION,
            MLAction.PLACE_OBJ_ON_COUNTER,
        )
    ):
        if not (
            _any_pot_fillable(multi_pot_state)
            and counter_has_onion is True
            and layout != "forced_coordination"
        ):
            if layout != "forced_coordination" or counter_has_dish is True:
                return MLAction.PICKUP_DISH, "lite_prefetch_dish_near_ready"

    # --- coordination_ring: READY pot must trigger dish chain, not more onions ---
    if (
        is_cr
        and held == "none"
        and proposed_action == MLAction.PICKUP_ONION
        and _any_pot_ready(multi_pot_state)
    ):
        return MLAction.PICKUP_DISH, "cr_ready_pickup_onion_to_dish"

    # --- counter_circuit: P0 must not grab dish when soup is READY (P1 scores) ---
    if (
        is_cc
        and agent_idx == 0
        and held == "none"
        and proposed_action == MLAction.PICKUP_DISH
        and _any_pot_ready(multi_pot_state)
    ):
        return MLAction.PICKUP_ONION, "cc_p0_ready_no_pickup_dish"

    # --- counter_circuit: P1 must not refill while soup waits in READY pot ---
    if (
        is_cc
        and agent_idx == 1
        and _any_pot_ready(multi_pot_state)
        and proposed_action in (MLAction.PICKUP_ONION, MLAction.PUT_ONION_IN_POT)
    ):
        if held == "none":
            return MLAction.PICKUP_DISH, "cc_p1_ready_no_onion_while_soup_ready"
        if held == "onion":
            return MLAction.PLACE_OBJ_ON_COUNTER, "cc_p1_stage_onion_while_soup_ready"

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
            if is_cc and agent_idx == 0:
                return MLAction.PICKUP_ONION, "cc_p0_ready_prefetch_onion"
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

    # --- counter_circuit: P0 should not pickup_dish before pots are underway ---
    if (
        is_cc
        and agent_idx == 0
        and held == "none"
        and proposed_action == MLAction.PICKUP_DISH
        and not _any_pot_ready(multi_pot_state)
    ):
        if _any_pot_fillable(multi_pot_state):
            return MLAction.PICKUP_ONION, "cc_p0_supplier_no_early_dish"
        return MLAction.WAIT, "cc_p0_supplier_no_early_dish"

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
        counter_dish_count=counter_dish_count,
    ):
        fallback = _nearest_scoring_action(
            joint_state,
            multi_pot_state,
            layout or "",
            agent_idx,
            counter_has_onion,
            counter_has_dish,
            counter_dish_count,
        )
        if is_cc and agent_idx == 1 and _any_pot_ready(multi_pot_state) and held == "none":
            if fallback in (MLAction.WAIT, MLAction.PICKUP_ONION, MLAction.PLACE_OBJ_ON_COUNTER):
                return MLAction.PICKUP_DISH, "cc_p1_ready_illegal_to_pickup_dish"
        if is_cc and agent_idx == 0 and _any_pot_ready(multi_pot_state) and held == "none":
            if fallback in (MLAction.WAIT, MLAction.PICKUP_DISH):
                return MLAction.PICKUP_ONION, "cc_p0_ready_illegal_to_pickup_onion"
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
            "counter_dish_count": 0,
            "counter_onion_count": 0,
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
            "counter_dish_count": 0,
            "counter_onion_count": 0,
            "intersect_count": 0,
        }

    has_o = False
    has_d = False
    dish_count = 0
    onion_count = 0
    for pos in intersect:
        obj = cs.get(pos, " ")
        if obj == "onion":
            has_o = True
            onion_count += 1
        elif obj == "dish":
            has_d = True
            dish_count += 1
    return {
        "counter_has_onion": has_o,
        "counter_has_dish": has_d,
        "counter_dish_count": dish_count,
        "counter_onion_count": onion_count,
        "intersect_count": len(intersect),
    }
