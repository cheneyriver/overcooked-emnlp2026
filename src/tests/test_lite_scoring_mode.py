"""Tests for --lite_scoring true mode (lite_correct_action + flow)."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proagent.lite_scoring_controller import (
    lite_correct_action,
    compute_counter_supply,
    lite_is_hard_illegal,
    lite_legal_actions,
)
from proagent.lite_scoring_prompt import (
    build_lite_planner_legal_retry,
    build_lite_retry_prompt,
    build_lite_scoring_prompt,
)
from proagent.overcooked_action_types import MLAction
from proagent.overcooked_state_adapter import (
    JointState,
    MultiPotStatus,
    PotSlotStatus,
    PotStatus,
)

try:
    import overcooked_ai_py  # noqa: F401
    HAS_OVERCOOKED = True
except Exception:
    HAS_OVERCOOKED = False


def _joint(self_held: str = "none", partner_held: str = "none", pot_onions: int = 0,
           cooking: bool = False, ready: bool = False, agent_idx: int = 0) -> JointState:
    is_empty = pot_onions == 0 and not cooking and not ready
    is_full = pot_onions >= 3 or cooking or ready
    pot = PotStatus(
        num_onions=3 if cooking or ready else pot_onions,
        is_cooking=cooking,
        is_ready=ready,
        is_empty=is_empty,
        is_full=is_full,
    )
    return JointState(
        self_idx=agent_idx,
        partner_idx=1 - agent_idx,
        self_held=self_held,
        partner_held=partner_held,
        self_pos=None,
        partner_pos=None,
        pot=pot,
    )


def _multipot(*specs) -> MultiPotStatus:
    """specs: (onions, cooking, ready) or (onions, cooking, ready, cook_steps_remaining)."""
    slots = []
    for i, spec in enumerate(specs):
        steps = None
        if len(spec) == 4:
            onions, cooking, ready, steps = spec
        else:
            onions, cooking, ready = spec
        is_empty = onions == 0 and not cooking and not ready
        slots.append(PotSlotStatus(
            index=i,
            num_onions=3 if cooking or ready else onions,
            is_cooking=cooking,
            is_ready=ready,
            is_empty=is_empty,
            cook_steps_remaining=steps,
        ))
    return MultiPotStatus(
        pots=tuple(slots),
        num_pots=len(slots),
        num_cooking=sum(1 for s in slots if s.is_cooking),
        num_ready=sum(1 for s in slots if s.is_ready),
        num_empty=sum(1 for s in slots if s.is_empty),
        num_partial=sum(
            1
            for s in slots
            if not s.is_empty and not s.is_cooking and not s.is_ready
        ),
    )


class TestLiteCorrectAction(unittest.TestCase):
    # 1. holding soup -> deliver_soup
    def test_holding_soup_forces_deliver(self):
        joint = _joint(self_held="soup")
        pots = _multipot((0, False, False))
        for proposed in (MLAction.WAIT, MLAction.PICKUP_ONION, MLAction.PLACE_OBJ_ON_COUNTER):
            final, reason = lite_correct_action(
                proposed, joint, pots, "cramped_room", 0,
            )
            self.assertEqual(final, MLAction.DELIVER_SOUP, msg=f"proposed={proposed}")
            self.assertEqual(reason, "force_deliver_holding_soup")

    def test_place_on_counter_while_holding_soup_is_hard_illegal(self):
        joint = _joint(self_held="soup")
        pots = _multipot((0, False, False))
        self.assertTrue(
            lite_is_hard_illegal(
                MLAction.PLACE_OBJ_ON_COUNTER, joint, pots, "counter_circuit", 1
            )
        )
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER, joint, pots, "counter_circuit", 1
        )
        self.assertEqual(final, MLAction.DELIVER_SOUP)
        self.assertEqual(reason, "force_deliver_holding_soup")

    # 2. holding dish + ready pot -> fill_dish_with_soup
    def test_holding_dish_ready_pot(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, False, True))
        for proposed in (MLAction.WAIT, MLAction.PICKUP_ONION, MLAction.DELIVER_SOUP):
            final, reason = lite_correct_action(
                proposed, joint, pots, "cramped_room", 0,
            )
            self.assertEqual(final, MLAction.FILL_SOUP)
            self.assertEqual(reason, "force_fill_dish_pot_ready")

    # 3. holding onion + pot needs onion -> put_onion_in_pot
    def test_holding_onion_fillable_pot(self):
        joint = _joint(self_held="onion")
        pots = _multipot((1, False, False))
        final, reason = lite_correct_action(
            MLAction.WAIT, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PUT_ONION_IN_POT)
        self.assertEqual(reason, "force_put_onion_pot_fillable")

    def test_holding_onion_accepts_proposed_put_onion(self):
        joint = _joint(self_held="onion")
        pots = _multipot((2, False, False))
        final, reason = lite_correct_action(
            MLAction.PUT_ONION_IN_POT, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PUT_ONION_IN_POT)
        self.assertIsNone(reason)

    # 4. empty + pot needs onion -> pickup_onion (proposal accepted, no override)
    def test_empty_pot_needs_onion_accepts_pickup_onion(self):
        joint = _joint(self_held="none")
        pots = _multipot((1, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertIsNone(reason)

    def test_empty_unknown_falls_back_to_pickup_onion(self):
        joint = _joint(self_held="none")
        pots = _multipot((0, False, False))
        final, reason = lite_correct_action(
            MLAction.UNKNOWN, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "lite_illegal_fallback")

    # 5. empty + pot cooking -> pickup_dish (proposal accepted)
    def test_empty_pot_cooking_accepts_pickup_dish(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, True, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertIsNone(reason)

    def test_empty_unknown_with_cooking_pot_falls_back(self):
        """When pots are full/cooking and no fillable pot, fallback to pickup_dish."""
        joint = _joint(self_held="none")
        pots = _multipot((3, True, False))
        final, reason = lite_correct_action(
            MLAction.UNKNOWN, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "lite_illegal_fallback")

    # Regression: GPT loops pickup_onion while pots are cooking; redirect.
    def test_pickup_onion_redirected_when_pot_cooking(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, True, False, 18))  # cooking but not soon
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "lite_pickup_onion_redirected_to_dish")

    def test_pickup_onion_waits_when_pot_full_but_idle(self):
        """If no pot can accept onion and none is cooking/ready, wait."""
        joint = _joint(self_held="none")
        # All pots either ready (1) — but it's ready not cooking so would still go to pickup_dish.
        # Use the edge case: imagine no pots at all (degenerate).
        pots = MultiPotStatus(pots=(), num_pots=0)
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "lite_pickup_onion_no_use")

    # 6. early dish pickup blocked when pot not near ready
    def test_early_dish_pickup_blocked(self):
        joint = _joint(self_held="none")
        pots = _multipot((0, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH, joint, pots, "cramped_room", 1,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "lite_early_dish_pickup_blocked")

    def test_dish_pickup_allowed_when_pot_2_onions(self):
        """At 2 onions and one more incoming, we still wait (max_pot_onions<2 only)."""
        joint = _joint(self_held="none")
        pots = _multipot((2, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH, joint, pots, "cramped_room", 0,
        )
        # max_pot_onions=2 disables the early-dish block; proposal goes through
        # the normal hard-precondition guard, which accepts it.
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertIsNone(reason)

    def test_counter_circuit_p0_ready_wait_supplies_next_pot(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, False, True), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.WAIT, joint, pots, "counter_circuit", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "cc_p0_ready_supply_next_pot")

    def test_counter_circuit_p0_ready_no_pickup_dish(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH, joint, pots, "counter_circuit", 0,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "cc_p0_ready_prefetch_onion")

    def test_cc_p1_hold_dish_until_pot_ready(self):
        joint = _joint(self_held="dish")
        pots = _multipot((2, True, False))
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER, joint, pots, "counter_circuit", 1,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "cc_p1_hold_dish_until_ready")

    def test_cc_p1_ready_wait_becomes_pickup_dish(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.WAIT, joint, pots, "counter_circuit", 1,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "cc_p1_ready_force_pickup_dish")

    def test_counter_circuit_ready_pot_pickup_onion_becomes_pickup_dish(self):
        joint = _joint(self_held="none")
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "counter_circuit", 1,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "cc_p1_ready_force_pickup_dish")

    def test_cc_p0_holding_onion_ready_with_fillable_pot_puts_onion(self):
        joint = _joint(self_held="onion")
        pots = _multipot((3, False, True), (1, False, False))
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER, joint, pots, "counter_circuit", 0,
        )
        self.assertEqual(final, MLAction.PUT_ONION_IN_POT)
        self.assertEqual(reason, "cc_p0_ready_put_onion_next_pot")

    def test_cc_p0_holding_dish_ready_stages_for_p1(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.FILL_SOUP, joint, pots, "counter_circuit", 0,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "cc_p0_stage_dish_for_p1")

    # 7. FC P0 empty + no counter onion -> wait
    def test_fc_p0_empty_no_counter_onion_waits(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((1, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "forced_coordination", 0,
            counter_has_onion=False, counter_has_dish=False,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "fc_p0_no_counter_onion")

    def test_fc_p0_empty_with_counter_onion_picks_up(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((1, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "forced_coordination", 0,
            counter_has_onion=True, counter_has_dish=False,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertIsNone(reason)

    def test_fc_p0_ready_no_counter_dish_waits_not_onion(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, False, True), (3, True, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION, joint, pots, "forced_coordination", 0,
            counter_has_onion=True, counter_has_dish=False,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "fc_p0_ready_wait_for_counter_dish")

    def test_fc_p0_cooking_with_dish_on_counter_does_not_pickup_dish(self):
        """Pot0 cooking, pot1 empty — P0 should take onion from counter, not loop dish."""
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, True, False), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH, joint, pots, "forced_coordination", 0,
            counter_has_onion=True, counter_has_dish=True,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "fc_p0_supply_fillable_pot_before_dish")

    def test_fc_p0_holding_onion_when_ready_stages_on_counter(self):
        joint = _joint(self_held="onion", agent_idx=0)
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.PUT_ONION_IN_POT,
            joint,
            pots,
            "forced_coordination",
            0,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "fc_p0_stage_onion_before_dish_chain")

    def test_fc_p0_holding_onion_cooking_soon_stages_on_counter(self):
        joint = _joint(self_held="onion", agent_idx=0)
        pots = _multipot((3, True, False, 4))
        final, reason = lite_correct_action(
            MLAction.WAIT,
            joint,
            pots,
            "forced_coordination",
            0,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "fc_p0_stage_onion_before_dish_chain")

    def test_fc_p0_ready_empty_hand_picks_dish_not_onion(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION,
            joint,
            pots,
            "forced_coordination",
            0,
            counter_has_onion=True,
            counter_has_dish=True,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "fc_p0_ready_pickup_dish_not_onion")

    def test_fc_p0_prefetch_dish_when_near_ready_on_counter(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, True, False, 3))
        final, reason = lite_correct_action(
            MLAction.WAIT,
            joint,
            pots,
            "forced_coordination",
            0,
            counter_has_onion=True,
            counter_has_dish=True,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "fc_p0_prefetch_dish_near_ready")

    def test_fc_p0_holding_dish_while_cooking_waits_not_restage(self):
        joint = _joint(self_held="dish", agent_idx=0)
        pots = _multipot((3, True, False, 18), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER, joint, pots, "forced_coordination", 0,
            counter_has_onion=True, counter_has_dish=True,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "fc_p0_hold_dish_until_ready")

    def test_fc_p1_counter_dish_cap_blocks_place(self):
        joint = _joint(self_held="dish", agent_idx=1)
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER,
            joint,
            pots,
            "forced_coordination",
            1,
            counter_has_dish=True,
            counter_dish_count=2,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "fc_p1_counter_dish_cap")

    def test_fc_p1_wait_while_pot_cooking_becomes_pickup_dish(self):
        """Scene like t=42: pot cooking, counter has onion, no dish — P1 must fetch dish."""
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((3, True, False, 6), (1, False, False))
        final, reason = lite_correct_action(
            MLAction.WAIT,
            joint,
            pots,
            "forced_coordination",
            1,
            counter_has_onion=True,
            counter_has_dish=False,
            counter_dish_count=0,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "fc_p1_supply_dish_for_cooking_pot")

    def test_fc_p1_reserve_slot_blocks_extra_dish_pickup(self):
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((2, False, False), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH,
            joint,
            pots,
            "forced_coordination",
            1,
            counter_has_onion=False,
            counter_has_dish=True,
            counter_dish_count=1,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "fc_p1_supply_onion_not_dish")

    def test_fc_p1_holding_dish_when_ready_places_on_counter(self):
        joint = _joint(self_held="dish", agent_idx=1)
        pots = _multipot((3, False, True))
        for proposed in (MLAction.FILL_SOUP, MLAction.WAIT, MLAction.PICKUP_DISH):
            final, reason = lite_correct_action(
                proposed, joint, pots, "forced_coordination", 1,
                counter_has_onion=False, counter_has_dish=False,
            )
            self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER, msg=f"proposed={proposed}")
            self.assertEqual(reason, "fc_p1_handoff_dish_when_ready")

    def test_fc_p1_illegal_fill_when_ready_fallbacks_to_place(self):
        joint = _joint(self_held="dish", agent_idx=1)
        pots = _multipot((3, False, True))
        final, reason = lite_correct_action(
            MLAction.FILL_SOUP, joint, pots, "forced_coordination", 1,
            counter_has_onion=False, counter_has_dish=False,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "fc_p1_handoff_dish_when_ready")

    # 8. FC P1 holding onion -> place_obj_on_counter
    def test_fc_p1_holding_onion_places_on_counter(self):
        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((1, False, False))
        for proposed in (MLAction.PUT_ONION_IN_POT, MLAction.WAIT, MLAction.PICKUP_ONION):
            final, reason = lite_correct_action(
                proposed, joint, pots, "forced_coordination", 1,
                counter_has_onion=False, counter_has_dish=False,
            )
            self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER, msg=f"proposed={proposed}")
            self.assertEqual(reason, "fc_p1_handoff_onion")

    def test_fc_fast_lane_p1_holding_onion_overrides_wait(self):
        from proagent.fc_fast_lane import apply_fc_fast_lane

        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((2, False, False), (2, False, False))
        final, reason = apply_fc_fast_lane(
            MLAction.WAIT, joint, pots, 1,
            counter_has_onion=False, counter_has_dish=True, counter_dish_count=1,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "fc_fast_p1_place_onion")

    def test_fc_fast_lane_p0_bad_pickup_dish_while_onion_needed(self):
        from proagent.fc_fast_lane import apply_fc_fast_lane

        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((2, False, False), (2, False, False))
        final, reason = apply_fc_fast_lane(
            MLAction.PICKUP_DISH, joint, pots, 0,
            counter_has_onion=True, counter_has_dish=True, counter_dish_count=1,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "fc_fast_p0_take_counter_onion")

    def test_fc_fast_lane_p1_empty_wait_becomes_fetch_onion(self):
        from proagent.fc_fast_lane import apply_fc_fast_lane

        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((2, False, False), (0, False, False))
        final, reason = apply_fc_fast_lane(
            MLAction.WAIT, joint, pots, 1,
            counter_has_onion=False, counter_has_dish=False,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "fc_fast_p1_fetch_onion")

    # 9. validate failure does not call Explainer repeatedly
    @unittest.skipUnless(HAS_OVERCOOKED, "overcooked_ai_py not installed in dev env")
    def test_lite_replan_does_not_call_explainer(self):
        """Lite mode short-circuits Explainer; correction is pure local."""
        from proagent.proagent import ProMediumLevelAgent

        agent = ProMediumLevelAgent.__new__(ProMediumLevelAgent)
        # Minimal attribute setup needed by _lite_replan_after_invalid
        agent.lite_scoring = True
        agent.use_skill_node = False
        agent.layout = "forced_coordination"
        agent.agent_index = 0
        agent.current_timestep = 7
        agent.time_to_wait = 0
        agent._counter_has_onion = False
        agent._counter_has_dish = False
        agent.episode_decision_log = []
        agent.mdp = MagicMock()
        # Explainer must NOT be touched.
        explainer = MagicMock()
        explainer.query.side_effect = AssertionError(
            "Explainer must not be called in lite mode"
        )
        agent.explainer = explainer
        # build_joint_state pulls from state.players[idx].held_object etc.
        # Provide a fake state with two empty-handed players.
        state = types.SimpleNamespace(
            players=[
                types.SimpleNamespace(
                    held_object=None,
                    has_object=lambda: False,
                ),
                types.SimpleNamespace(
                    held_object=None,
                    has_object=lambda: False,
                ),
            ],
            players_pos_and_or=[((0, 0), (0, 1)), ((1, 0), (0, 1))],
            timestep=7,
        )
        agent.mdp.get_pot_states = MagicMock(return_value={
            "empty": [(2, 2)],
            "cooking": [],
            "ready": [],
            "1_items": [],
            "2_items": [],
            "3_items": [],
        })
        agent.mdp.get_partially_full_pots = MagicMock(return_value=[])

        result = agent._lite_replan_after_invalid(state)
        self.assertEqual(result, "wait(1)")
        explainer.query.assert_not_called()
        events = [e["event"] for e in agent.episode_decision_log]
        self.assertIn("lite_replan_after_invalid", events)

    def test_lite_correct_action_handles_unknown(self):
        """UNKNOWN proposed always lands on a safe scoring step (no exception)."""
        joint = _joint(self_held="soup")
        pots = _multipot((0, False, False))
        final, _ = lite_correct_action(
            MLAction.UNKNOWN, joint, pots, "cramped_room", 0,
        )
        # Holding soup overrides everything.
        self.assertEqual(final, MLAction.DELIVER_SOUP)

    def test_lite_correct_action_is_pure_python_no_explainer_dependency(self):
        """Sanity check: lite_correct_action never touches Module / Explainer.

        Verifies the function imports / module surface lite_correct_action and
        compute_counter_supply only depend on the structured state classes.
        This is the equivalent of asserting "no Explainer call" without having
        to instantiate ProMediumLevelAgent (which requires overcooked_ai_py).
        """
        import proagent.lite_scoring_controller as ctrl

        with open(ctrl.__file__, "r", encoding="utf-8") as f:
            src = f.read()
        for forbidden in ("modules", "openai", "Module", "explainer"):
            self.assertNotIn(forbidden, src, msg=f"lite controller imports {forbidden!r}")


class TestLiteLegalActions(unittest.TestCase):
    def test_dish_while_cooking_allows_wait_not_fill(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, True, False))
        allowed = lite_legal_actions(joint, pots, "cramped_room", 0)
        self.assertIn(MLAction.WAIT, allowed)
        self.assertIn(MLAction.PLACE_OBJ_ON_COUNTER, allowed)
        self.assertNotIn(MLAction.FILL_SOUP, allowed)
        self.assertNotIn(MLAction.PICKUP_ONION, allowed)

    def test_pickup_with_dish_is_hard_illegal(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, True, False))
        self.assertTrue(
            lite_is_hard_illegal(
                MLAction.PICKUP_ONION, joint, pots, "cramped_room", 0
            )
        )

    def test_ready_pot_allows_fill(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, False, True))
        allowed = lite_legal_actions(joint, pots, "cramped_room", 0)
        self.assertIn(MLAction.FILL_SOUP, allowed)

    def test_fc_p1_with_onion_cannot_put_directly(self):
        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((1, False, False))
        allowed = lite_legal_actions(
            joint,
            pots,
            "forced_coordination",
            1,
            counter_has_onion=False,
            counter_has_dish=False,
        )
        self.assertIn(MLAction.PLACE_OBJ_ON_COUNTER, allowed)
        self.assertNotIn(MLAction.PUT_ONION_IN_POT, allowed)


class TestLiteScoringPrompt(unittest.TestCase):
    def test_lite_prompt_lists_output_mla_set(self):
        joint = _joint(self_held="dish")
        pots = _multipot((3, True, False))
        text = build_lite_scoring_prompt("cramped_room", 0, joint, pots)
        allowed_section = text.split("### Output", 1)[1]
        self.assertIn("Output EXACTLY ONE MLA from this set", allowed_section)
        self.assertIn("wait(1)", allowed_section)
        self.assertIn("place_obj_on_counter", allowed_section)
        self.assertIn("fill_dish_with_soup", allowed_section)
        self.assertIn("pickup_onion", allowed_section)

    def test_lite_legal_retry_prompt_references_illegal_choice(self):
        text = build_lite_planner_legal_retry(
            "BASE",
            illegal_action="pickup_onion",
            explanation="pickup_onion requires empty hands (you hold dish)",
        )
        self.assertIn("previous choice was illegal", text.lower())
        self.assertIn("pickup_onion", text)

    def test_lite_prompt_shows_cook_steps_remaining(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, True, False, 4))
        text = build_lite_scoring_prompt("coordination_ring", 0, joint, pots)
        self.assertIn("~4 steps until ready", text)
        self.assertIn("Pot timing", text)

    def test_lite_prompt_fc_shows_dish_count_cap(self):
        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((2, False, False), (0, False, False))
        text = build_lite_scoring_prompt(
            "forced_coordination",
            1,
            joint,
            pots,
            counter_has_onion=False,
            counter_has_dish=True,
            counter_dish_count=1,
        )
        self.assertIn("dish count=1", text)
        self.assertIn("max 2", text)

    def test_lite_prompt_for_fc_p0_includes_counter_rule(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((1, False, False))
        text = build_lite_scoring_prompt(
            "forced_coordination", 0, joint, pots,
            counter_has_onion=False, counter_has_dish=False, timestep=3,
        )
        self.assertIn("Player 0", text)
        self.assertIn("forced_coordination", text)
        self.assertIn("shared counter", text.lower())
        self.assertIn("Scene 3", text)

    def test_lite_prompt_for_fc_p1_supplier_rules(self):
        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((0, False, False))
        text = build_lite_scoring_prompt(
            "forced_coordination", 1, joint, pots,
            counter_has_onion=False, counter_has_dish=False, timestep=10,
        )
        self.assertIn("place_obj_on_counter", text)
        self.assertIn("supplier", text.lower())

    def test_lite_prompt_for_coordination_ring_counter_relay(self):
        joint = _joint(self_held="onion", agent_idx=1)
        pots = _multipot((3, True, False), (3, True, False))
        text = build_lite_scoring_prompt(
            "coordination_ring",
            1,
            joint,
            pots,
            counter_has_onion=False,
            counter_has_dish=False,
            timestep=12,
        )
        self.assertIn("PRIMARY GOAL", text)
        self.assertIn("FILL POTS", text)
        self.assertIn("Teammate coordination", text)
        self.assertIn("NEVER pickup_dish", text)

    def test_lite_prompt_for_coordination_ring_p0_same_fill_goal(self):
        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((2, True, False), (0, False, False))
        text = build_lite_scoring_prompt("coordination_ring", 0, joint, pots)
        self.assertIn("Player 0 and Player 1", text)
        self.assertIn("FILL POTS", text)
        self.assertIn("any pot still needs onions", text.lower())

    def test_lite_correct_hold_dish_near_ready_waits_not_place(self):
        joint = _joint(self_held="dish", agent_idx=0)
        pots = _multipot((3, True, False, 4))
        final, reason = lite_correct_action(
            MLAction.PLACE_OBJ_ON_COUNTER,
            joint,
            pots,
            "coordination_ring",
            0,
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "lite_hold_dish_near_ready_pot")

    def test_lite_correct_cr_onion_buffer_both_cooking(self):
        joint = _joint(self_held="onion", agent_idx=0)
        pots = _multipot((3, True, False), (3, True, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION,
            joint,
            pots,
            "coordination_ring",
            0,
        )
        self.assertEqual(final, MLAction.PLACE_OBJ_ON_COUNTER)
        self.assertEqual(reason, "cr_onion_buffer_both_cooking")

    def test_lite_correct_cr_fill_pot_before_dish(self):
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((1, False, False), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_DISH,
            joint,
            pots,
            "coordination_ring",
            1,
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "cr_fill_pot_before_dish")

    def test_lite_correct_cr_ready_redirects_pickup_onion(self):
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((3, False, True), (0, False, False))
        final, reason = lite_correct_action(
            MLAction.PICKUP_ONION,
            joint,
            pots,
            "coordination_ring",
            1,
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "coordination_ring_ready_force_pickup_dish")

    def test_lite_prompt_for_normal_layout_uses_generic_rules(self):
        joint = _joint(self_held="onion", agent_idx=0)
        pots = _multipot((2, False, False))
        text = build_lite_scoring_prompt(
            "cramped_room", 0, joint, pots,
        )
        self.assertIn("put_onion_in_pot", text)
        self.assertIn("pickup_onion", text)
        self.assertNotIn("forced_coordination", text)

    def test_lite_prompt_includes_partner_plan_block(self):
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((3, True, False))
        block = (
            "### Teammate plan (this timestep, binding)\n"
            '<Player 0> already chose: "pickup_dish" (holding none).\n'
        )
        text = build_lite_scoring_prompt(
            "cramped_room", 1, joint, pots, partner_plan_block=block,
        )
        self.assertIn("pickup_dish", text)
        self.assertIn("Teammate plan", text)

    def test_lite_prompt_includes_partner_message_block(self):
        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((3, True, False))
        text = build_lite_scoring_prompt(
            "forced_coordination",
            1,
            joint,
            pots,
            partner_message_block=(
                "### Teammate message (natural language)\n"
                "<Player 0> says: \"Please put a dish on the shared counter.\"\n"
            ),
        )
        self.assertIn("Teammate message", text)
        self.assertIn("Please put a dish on the shared counter", text)

    def test_lite_retry_prompt_explains_invalid_action(self):
        prompt = build_lite_retry_prompt(
            "BASE",
            invalid_action="pickup_onion",
            correction_reason="lite_illegal_fallback",
            held_object="dish",
        )
        self.assertIn("Previous MLA was invalid", prompt)
        self.assertIn("pickup_onion", prompt)
        self.assertIn("holding one (empty) dish", prompt)
        self.assertIn("place_obj_on_counter", prompt)


class TestLiteCoordination(unittest.TestCase):
    def test_board_publish_and_read(self):
        from proagent.lite_coordination import LiteCoordinationBoard

        board = LiteCoordinationBoard()
        board.publish(
            5,
            0,
            "pickup_dish",
            self_held="none",
            teammate_message="Please place a dish on the counter.",
        )
        plan = board.get_partner_plan(5, 1)
        self.assertEqual(plan["final_action"], "pickup_dish")
        self.assertIn("dish", plan["teammate_message"])

    def test_partner_message_block_render(self):
        from proagent.lite_coordination import format_partner_message_block

        text = format_partner_message_block(
            {"teammate_message": "Please place a dish on the counter."},
            0,
        )
        self.assertIn("Teammate message", text)
        self.assertIn("Please place a dish", text)

    def test_p1_yields_duplicate_pickup_dish(self):
        from proagent.lite_coordination import resolve_lite_partner_conflict

        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((1, False, False))
        partner = {"final_action": "pickup_dish", "self_held": "none"}
        final, reason = resolve_lite_partner_conflict(
            MLAction.PICKUP_DISH, partner, 1, joint, pots
        )
        self.assertEqual(final, MLAction.PICKUP_ONION)
        self.assertEqual(reason, "lite_coord_yield_pickup_onion")

    def test_p0_does_not_yield(self):
        from proagent.lite_coordination import resolve_lite_partner_conflict

        joint = _joint(self_held="none", agent_idx=0)
        pots = _multipot((3, True, False))
        final, reason = resolve_lite_partner_conflict(
            MLAction.PICKUP_DISH, {"final_action": "pickup_dish"}, 0, joint, pots
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertIsNone(reason)

    def test_p1_yields_duplicate_fill_executor_string(self):
        """Board publishes fill_dish_with_soup; enum value is fill_soup."""
        from proagent.lite_coordination import resolve_lite_partner_conflict

        joint = _joint(self_held="dish", agent_idx=1)
        pots = _multipot((3, True, False))
        partner = {"final_action": "fill_dish_with_soup", "self_held": "dish"}
        final, reason = resolve_lite_partner_conflict(
            MLAction.FILL_SOUP, partner, 1, joint, pots
        )
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "lite_coord_yield_wait")

    def test_cr_p1_yields_duplicate_pickup_onion_to_dish(self):
        from proagent.lite_coordination import resolve_lite_partner_conflict

        joint = _joint(self_held="none", agent_idx=1)
        pots = _multipot((3, True, False), (0, False, False))
        partner = {"final_action": "pickup_onion", "self_held": "none"}
        final, reason = resolve_lite_partner_conflict(
            MLAction.PICKUP_ONION,
            partner,
            1,
            joint,
            pots,
            layout="coordination_ring",
        )
        self.assertEqual(final, MLAction.PICKUP_DISH)
        self.assertEqual(reason, "lite_coord_cr_yield_dish")

    def test_lite_mode_wires_skill_injection_into_planner_prompt(self):
        """Lite planner path must call _lite_prompt_with_skill and log retrieval."""
        proagent_py = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "proagent",
            "proagent.py",
        )
        with open(proagent_py, encoding="utf-8") as f:
            src = f.read()
        self.assertIn("def _lite_prompt_with_skill(self, state, base_prompt: str):", src)
        self.assertIn(
            "prompt, skill_retrieval_log = self._lite_prompt_with_skill(state, base_prompt)",
            src,
        )
        self.assertIn('"skill_retrieval": skill_retrieval_log', src)
        self.assertIn("self.use_skill_node = bool(use_skill_node)", src)
        self.assertNotIn("bool(use_skill_node) and not self.lite_scoring", src)


if __name__ == "__main__":
    unittest.main()
