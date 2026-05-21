"""PR-A / PR-B: fill only when pot ready; lite stuck MLA timeout."""

from __future__ import annotations

import os
import sys
import types
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proagent.lite_scoring_controller import lite_correct_action
from proagent.lite_scoring_prompt import build_lite_scoring_prompt
from proagent.overcooked_action_types import MLAction
from proagent.overcooked_state_adapter import (
    JointState,
    MultiPotStatus,
    PotSlotStatus,
    PotStatus,
)

try:
    import pkg_resources

    pkg_resources.get_distribution("overcooked_ai")
    HAS_OVERCOOKED = True
except Exception:
    HAS_OVERCOOKED = False


def _joint(self_held: str = "none", partner_held: str = "none", agent_idx: int = 0) -> JointState:
    pot = PotStatus(
        num_onions=3,
        is_cooking=True,
        is_ready=False,
        is_empty=False,
        is_full=True,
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


def _multipot(cooking: bool = False, ready: bool = False) -> MultiPotStatus:
    slot = PotSlotStatus(
        index=0,
        num_onions=3,
        is_cooking=cooking,
        is_ready=ready,
        is_empty=False,
    )
    return MultiPotStatus(
        pots=(slot,),
        num_pots=1,
        num_cooking=1 if cooking else 0,
        num_ready=1 if ready else 0,
        num_empty=0,
        num_partial=0,
    )


class TestFillRequiresReady(unittest.TestCase):
    def test_fill_requires_ready_not_cooking(self):
        joint = _joint(self_held="dish")
        pots = _multipot(cooking=True, ready=False)
        final, reason = lite_correct_action(
            MLAction.FILL_SOUP, joint, pots, "cramped_room", 0,
        )
        self.assertNotEqual(final, MLAction.FILL_SOUP)
        self.assertEqual(final, MLAction.WAIT)
        self.assertEqual(reason, "lite_fill_blocked_pot_cooking")

    def test_fill_allowed_when_ready(self):
        joint = _joint(self_held="dish")
        pots = _multipot(cooking=False, ready=True)
        final, reason = lite_correct_action(
            MLAction.FILL_SOUP, joint, pots, "cramped_room", 0,
        )
        self.assertEqual(final, MLAction.FILL_SOUP)
        self.assertIsNone(reason)

    def test_prompt_mentions_no_fill_while_cooking(self):
        joint = _joint(self_held="dish")
        pots = _multipot(cooking=True, ready=False)
        text = build_lite_scoring_prompt(
            "cramped_room", 0, joint, pots, timestep=0,
        )
        self.assertIn("pot is cooking (not ready)", text)
        self.assertIn("fill_dish_with_soup only when pot is READY", text)
        self.assertIn("fill_dish_with_soup only when pot is READY", text)

    def test_stuck_hint_injected_in_prompt(self):
        joint = _joint(self_held="dish")
        pots = _multipot(cooking=True, ready=False)
        text = build_lite_scoring_prompt(
            "cramped_room", 0, joint, pots, stuck_hint="test stuck hint",
        )
        self.assertIn("test stuck hint", text)
        self.assertIn("Previous action got stuck", text)

    @unittest.skipUnless(HAS_OVERCOOKED, "overcooked_ai_py required for validate")
    def test_validate_fill_requires_ready_not_cooking(self):
        from proagent.proagent import ProMediumLevelAgent

        agent = ProMediumLevelAgent.__new__(ProMediumLevelAgent)
        agent.current_ml_action = "fill_dish_with_soup"
        agent.mdp = MagicMock()
        agent.mdp.get_pot_states.return_value = {
            "empty": [],
            "cooking": [(1, 1)],
            "ready": [],
            "1_items": [],
            "2_items": [],
            "3_items": [],
        }
        agent.mdp.get_partially_full_pots.return_value = []
        agent.mdp.get_empty_counter_locations.return_value = []

        dish = types.SimpleNamespace(name="dish")
        player = types.SimpleNamespace(
            held_object=dish,
            has_object=lambda: True,
            get_object=lambda: dish,
        )
        state = types.SimpleNamespace(players=[player, player])

        self.assertFalse(agent.validate_current_ml_action(state))


@unittest.skipUnless(HAS_OVERCOOKED, "overcooked_ai_py required for ProMediumLevelAgent")
class TestLiteStuckTimeout(unittest.TestCase):
    def _make_agent_for_stuck(self):
        from proagent.proagent import ProMediumLevelAgent

        agent = ProMediumLevelAgent.__new__(ProMediumLevelAgent)
        agent.lite_scoring = True
        agent.lite_stuck_timeout_steps = 10
        agent.agent_index = 0
        agent.current_timestep = 5
        agent.layout = "cramped_room"
        agent._lite_stuck_hint = None
        agent.episode_decision_log = []
        agent.current_ml_action = "fill_dish_with_soup"
        agent.current_ml_action_steps = 10

        onion = types.SimpleNamespace(name="onion")
        empty = types.SimpleNamespace(
            held_object=None,
            has_object=lambda: False,
            get_object=lambda: None,
        )
        dish = types.SimpleNamespace(
            held_object=types.SimpleNamespace(name="dish"),
            has_object=lambda: True,
            get_object=lambda: types.SimpleNamespace(name="dish"),
        )
        agent.mdp = MagicMock()
        agent.mdp.get_pot_states.return_value = {
            "empty": [],
            "cooking": [(1, 1)],
            "ready": [],
            "1_items": [],
            "2_items": [],
            "3_items": [],
        }
        agent.mdp.get_partially_full_pots.return_value = []
        agent.mdp.get_empty_counter_locations.return_value = []

        state = types.SimpleNamespace(
            timestep=5,
            players=[dish, empty],
            players_pos_and_or=[((0, 0), (0, 1)), ((1, 0), (0, 1))],
        )
        agent.check_current_ml_action_done = MagicMock(return_value=False)
        agent.generate_ml_action = MagicMock(return_value="wait(1)")
        agent.generate_failure_feedback = MagicMock(
            side_effect=AssertionError("Explainer path must not run on stuck timeout")
        )
        return agent, state

    def test_lite_stuck_timeout_clears_current_mla(self):
        agent, state = self._make_agent_for_stuck()
        fired = agent._lite_maybe_abort_stuck_mla(state)
        self.assertTrue(fired)
        agent.generate_ml_action.assert_called_once()
        self.assertEqual(agent.current_ml_action, "wait(1)")
        self.assertEqual(agent.current_ml_action_steps, 0)
        events = [e["event"] for e in agent.episode_decision_log]
        self.assertIn("lite_stuck_timeout", events)
        log = next(e for e in agent.episode_decision_log if e["event"] == "lite_stuck_timeout")
        self.assertEqual(log["previous_ml_action"], "fill_dish_with_soup")
        self.assertEqual(log["current_ml_action_steps"], 10)

    def test_stuck_timeout_does_not_call_explainer(self):
        agent, state = self._make_agent_for_stuck()
        agent._lite_maybe_abort_stuck_mla(state)
        agent.generate_failure_feedback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
