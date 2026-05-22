"""FC fast-lane: post-corrector supply/delivery nudge (forced_coordination only).

Runs after ``lite_correct_action`` and before partner-yield. Targets *bad*
``wait(1)`` — when the shared-counter pipeline can advance — without
replacing the full corrector or entropy comm.

High-score FC still uses many legitimate waits (P0 at empty counter, P1
holding dish cap). This module only overrides idle waits when a clear supply
or score action is available.
"""

from __future__ import annotations

from typing import Optional, Tuple

from proagent.lite_scoring_controller import (
    FC_COUNTER_MAX_DISHES,
    LITE_NEAR_READY_STEPS,
    _any_pot_cooking,
    _any_pot_cooking_soon,
    _any_pot_fillable,
    _any_pot_ready,
    _fc_p1_block_more_dishes,
)
from proagent.overcooked_action_types import MLAction
from proagent.overcooked_state_adapter import JointState, MultiPotStatus


def apply_fc_fast_lane(
    action: MLAction,
    joint_state: JointState,
    multi_pot: MultiPotStatus,
    agent_idx: int,
    *,
    counter_has_onion: Optional[bool] = None,
    counter_has_dish: Optional[bool] = None,
    counter_dish_count: Optional[int] = None,
) -> Tuple[MLAction, Optional[str]]:
    """Return ``(action, reason)``; reason set only when this layer overrides."""
    held = joint_state.self_held
    if action != MLAction.WAIT and not (
        agent_idx == 0
        and held == "none"
        and action == MLAction.PICKUP_DISH
        and counter_has_dish is True
        and not _any_pot_ready(multi_pot)
        and not _any_pot_cooking_soon(multi_pot)
    ):
        return action, None

    # --- P1 supplier: never idle while holding onion ---
    if agent_idx == 1 and held == "onion":
        return MLAction.PLACE_OBJ_ON_COUNTER, "fc_fast_p1_place_onion"

    # --- P1: fetch onion when counter has no onion and pots still need onions ---
    if (
        agent_idx == 1
        and held == "none"
        and counter_has_onion is not True
        and _any_pot_fillable(multi_pot)
    ):
        if action == MLAction.WAIT:
            return MLAction.PICKUP_ONION, "fc_fast_p1_fetch_onion"
        if (
            action == MLAction.PICKUP_DISH
            and not (_any_pot_cooking(multi_pot) or _any_pot_ready(multi_pot))
        ):
            return MLAction.PICKUP_ONION, "fc_fast_p1_fetch_onion_not_dish"

    # --- P1: stage dish when pots cook/ready and counter has no dish ---
    if (
        agent_idx == 1
        and held == "none"
        and counter_has_dish is not True
        and (_any_pot_cooking(multi_pot) or _any_pot_ready(multi_pot))
        and not _fc_p1_block_more_dishes(
            counter_dish_count,
            counter_has_onion,
            multi_pot,
            pot_ready=_any_pot_ready(multi_pot),
        )
    ):
        if action == MLAction.WAIT:
            return MLAction.PICKUP_DISH, "fc_fast_p1_supply_dish"

    # --- P0: take counter onion to fill pots (not while soup ready waiting for dish) ---
    if (
        agent_idx == 0
        and held == "none"
        and counter_has_onion is True
        and _any_pot_fillable(multi_pot)
        and not _any_pot_ready(multi_pot)
    ):
        if action in (MLAction.WAIT, MLAction.PICKUP_DISH):
            return MLAction.PICKUP_ONION, "fc_fast_p0_take_counter_onion"

    # --- P0: score when ready and dish on counter ---
    if (
        agent_idx == 0
        and held == "none"
        and _any_pot_ready(multi_pot)
        and counter_has_dish is True
        and action == MLAction.WAIT
    ):
        return MLAction.PICKUP_DISH, "fc_fast_p0_ready_pickup_dish"

    return action, None
