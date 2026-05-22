"""Shared planner intents for lite dual-ProAgent runs (avoid symmetric competition).

P0 plans first (AgentGroup order), publishes final MLA; P1 reads it in the
prompt and a small post-correction step yields on duplicate competing actions.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from proagent.overcooked_action_types import MLAction, canonicalize_ml_action
from proagent.overcooked_state_adapter import JointState, MultiPotStatus


# Only one agent should do these on a single pot at the same time.
_COMPETING_MLAS = frozenset({
    "pickup_dish",
    "fill_dish_with_soup",
    "deliver_soup",
})
_COMPETING_MLA_ENUMS = frozenset({
    MLAction.PICKUP_DISH,
    MLAction.FILL_SOUP,
    MLAction.DELIVER_SOUP,
})


class LiteCoordinationBoard:
    """Per-episode shared board: (timestep, agent_idx) -> published plan."""

    def __init__(self) -> None:
        self._plans: Dict[Tuple[int, int], Dict[str, Any]] = {}
        self.latest_entropy: Dict[int, Dict[str, Any]] = {}
        self.latest_comm: Dict[int, Dict[str, Any]] = {}

    def publish(
        self,
        timestep: int,
        agent_idx: int,
        final_action: str,
        *,
        self_held: Optional[str] = None,
        teammate_message: Optional[str] = None,
    ) -> None:
        self._plans[(timestep, agent_idx)] = {
            "final_action": final_action,
            "self_held": self_held,
            "teammate_message": teammate_message,
        }
        cutoff = timestep - 2
        for key in list(self._plans):
            if key[0] < cutoff:
                del self._plans[key]

    def get_partner_plan(
        self, timestep: int, agent_idx: int
    ) -> Optional[Dict[str, Any]]:
        return self._plans.get((timestep, 1 - agent_idx))

    def update_entropy_comm(
        self,
        player_id: int,
        entropy_info: dict,
        comm_message: dict,
    ) -> None:
        self.latest_entropy[player_id] = entropy_info
        self.latest_comm[player_id] = comm_message

    def get_partner_entropy_comm(self, player_id: int) -> Dict[str, Any]:
        partner_id = 1 - player_id
        return {
            "entropy": self.latest_entropy.get(partner_id),
            "comm": self.latest_comm.get(partner_id),
        }


def format_partner_plan_block(
    partner_plan: Optional[Dict[str, Any]], partner_idx: int
) -> str:
    if not partner_plan:
        return ""
    action = partner_plan.get("final_action") or "unknown"
    held = partner_plan.get("self_held") or "unknown"
    return (
        f"### Teammate plan (this timestep, binding)\n"
        f"<Player {partner_idx}> already chose: \"{action}\" "
        f"(holding {held}).\n"
        f"Do NOT pick the same competing action "
        f"(pickup_dish, fill_dish_with_soup, deliver_soup). "
        f"Choose a complementary action (e.g. supply onions, wait(1)).\n"
    )


def format_partner_message_block(
    partner_plan: Optional[Dict[str, Any]], partner_idx: int
) -> str:
    if not partner_plan:
        return ""
    message = (partner_plan.get("teammate_message") or "").strip()
    if not message:
        return ""
    return (
        f"### Teammate message (natural language)\n"
        f"<Player {partner_idx}> says: \"{message}\"\n"
        f"If this request is feasible and legal, prioritize helping this step.\n"
    )


def resolve_lite_partner_conflict(
    final_action: MLAction,
    partner_plan: Optional[Dict[str, Any]],
    agent_idx: int,
    joint_state: JointState,
    multi_pot_state: MultiPotStatus,
    *,
    layout: str = "",
) -> Tuple[MLAction, Optional[str]]:
    """If P1 duplicates P0's competing MLA, yield to a complementary action."""
    if agent_idx == 0 or not partner_plan:
        return final_action, None
    partner_mla = partner_plan.get("final_action")
    if not partner_mla:
        return final_action, None
    # Board stores executor strings (e.g. fill_dish_with_soup); enum .value differs.
    if canonicalize_ml_action(partner_mla) != final_action:
        return final_action, None

    if (layout or "") == "coordination_ring":
        if (
            final_action == MLAction.PICKUP_ONION
            and canonicalize_ml_action(partner_mla) == MLAction.PICKUP_ONION
        ):
            held = joint_state.self_held
            if held == "onion":
                if _pot_fillable(multi_pot_state):
                    return MLAction.PUT_ONION_IN_POT, "lite_coord_cr_yield_put_onion"
                return MLAction.PLACE_OBJ_ON_COUNTER, "lite_coord_cr_yield_place_onion"
            if held == "none":
                if _pot_cooking(multi_pot_state) and not _pot_ready(multi_pot_state):
                    return MLAction.PICKUP_DISH, "lite_coord_cr_yield_dish"
                if _pot_fillable(multi_pot_state):
                    return MLAction.WAIT, "lite_coord_cr_yield_pickup_onion"
            return MLAction.WAIT, "lite_coord_cr_yield_wait"

    if final_action not in _COMPETING_MLA_ENUMS:
        return final_action, None

    held = joint_state.self_held
    if held == "soup":
        return final_action, None  # must deliver

    if final_action == MLAction.PICKUP_DISH:
        if held == "onion":
            if _pot_fillable(multi_pot_state):
                return MLAction.PUT_ONION_IN_POT, "lite_coord_yield_put_onion"
            return MLAction.PLACE_OBJ_ON_COUNTER, "lite_coord_yield_place_onion"
        if held == "none" and _pot_fillable(multi_pot_state):
            return MLAction.PICKUP_ONION, "lite_coord_yield_pickup_onion"
        return MLAction.WAIT, "lite_coord_yield_wait"

    if final_action in (MLAction.FILL_SOUP, MLAction.DELIVER_SOUP):
        if held == "onion" and _pot_fillable(multi_pot_state):
            return MLAction.PUT_ONION_IN_POT, "lite_coord_yield_put_onion"
        return MLAction.WAIT, "lite_coord_yield_wait"

    return MLAction.WAIT, "lite_coord_yield_wait"


def _pot_fillable(multi_pot: MultiPotStatus) -> bool:
    if not multi_pot or not multi_pot.pots:
        return False
    return any(
        not p.is_cooking and not p.is_ready and p.num_onions < 3
        for p in multi_pot.pots
    )


def _pot_ready(multi_pot: MultiPotStatus) -> bool:
    if not multi_pot or not multi_pot.pots:
        return False
    return any(p.is_ready for p in multi_pot.pots)


def _pot_cooking(multi_pot: MultiPotStatus) -> bool:
    if not multi_pot or not multi_pot.pots:
        return False
    return any(p.is_cooking for p in multi_pot.pots)
