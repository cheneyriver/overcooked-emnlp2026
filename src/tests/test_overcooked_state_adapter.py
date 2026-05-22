#!/usr/bin/env python3
import os
import sys
import types
import unittest
from collections import defaultdict
from unittest.mock import MagicMock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proagent.overcooked_state_adapter import (
    extract_pot_status,
    extract_multi_pot_status,
    _cook_steps_remaining_at_pos,
)


class TestOvercookedStateAdapter(unittest.TestCase):
    def test_v001_nested_cooking_pot(self):
        pot_states = {
            "empty": [],
            "onion": {
                "cooking": [(1, 2)],
                "ready": [],
                "partially_full": [],
            },
            "tomato": defaultdict(list),
        }
        status = extract_pot_status(MagicMock(), mdp=None, pot_states=pot_states)
        self.assertTrue(status.is_cooking)
        self.assertEqual(status.num_onions, 3)

    def test_v110_top_level_cooking(self):
        pot_states = {
            "empty": [],
            "cooking": [(0, 1)],
            "ready": [],
        }
        status = extract_pot_status(MagicMock(), mdp=None, pot_states=pot_states)
        self.assertTrue(status.is_cooking)

    def test_cook_steps_remaining_from_soup_state(self):
        state = MagicMock()
        obj = types.SimpleNamespace(name="soup", state=("onion", 3, 17))
        state.get_object.return_value = obj
        mdp = MagicMock()
        mdp.soup_cooking_time = 20
        self.assertEqual(_cook_steps_remaining_at_pos(state, (1, 1), mdp), 3)

    def test_multi_pot_status_includes_cook_steps(self):
        state = MagicMock()
        obj = types.SimpleNamespace(name="soup", state=("onion", 3, 18))
        state.get_object.return_value = obj
        mdp = MagicMock()
        mdp.soup_cooking_time = 20
        pot_states = {
            "empty": [],
            "cooking": [(1, 1)],
            "ready": [],
        }
        multi = extract_multi_pot_status(state, mdp=mdp, pot_states=pot_states)
        self.assertEqual(multi.pots[0].cook_steps_remaining, 2)

    def test_multi_pot_status_counts_categories(self):
        pot_states = {
            "empty": [(0, 0)],
            "cooking": [(1, 1)],
            "ready": [(2, 2)],
        }
        multi = extract_multi_pot_status(MagicMock(), mdp=None, pot_states=pot_states)
        self.assertEqual(multi.num_pots, 3)
        self.assertEqual(multi.num_cooking, 1)
        self.assertEqual(multi.num_ready, 1)
        self.assertEqual(multi.num_empty, 1)


if __name__ == "__main__":
    unittest.main()
