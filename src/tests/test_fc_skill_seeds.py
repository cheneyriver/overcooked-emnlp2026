#!/usr/bin/env python3
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skill_graph.fc_skill_seeds import fc_baseline_skill_nodes, merge_fc_baseline_nodes
from skill_graph.skill_environment import match_situational_triggers


class TestFcSkillSeeds(unittest.TestCase):
    def test_merge_adds_baseline_nodes(self):
        merged = merge_fc_baseline_nodes([])
        ids = {n["node_id"] for n in merged}
        self.assertIn("forced_coordination_p1_supply_dish_while_cooking", ids)
        self.assertIn("forced_coordination_p0_stage_onion_before_dish_chain", ids)

    def test_trigger_fc_p1_supply_dish(self):
        nodes = fc_baseline_skill_nodes()
        ctx = {
            "layout": "forced_coordination",
            "agent_idx": 1,
            "self_status": "holding_nothing",
            "pot_status": "cooking",
            "counter_supply": {"no_dish_on_counter": True, "counter_supply_known": True},
        }
        hit = match_situational_triggers(ctx, {}, nodes)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[2], "trigger_fc_p1_supply_dish")


if __name__ == "__main__":
    unittest.main()
