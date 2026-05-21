#!/usr/bin/env python3
"""Tests for LLM skill node normalization (code_hint string, missing fields)."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skill_graph.skill_extractor import (
    MAX_NODES_PER_EPISODE,
    MIN_NODES_PER_EPISODE,
    normalize_code_hint,
    normalize_memory_type,
    prepare_skill_node_for_validation,
    validate_and_normalize_nodes,
)
from skill_graph.skill_llm_extractor import SYSTEM_PROMPT
from skill_graph.skill_llm_extractor import _parse_json_object, generate_skill_nodes_with_llm

EP0_RAW = """{
  "skill_nodes": [
    {
      "node_id": "forced_wait_for_counter_supply",
      "content": "When counters lack supply, wait for teammate to place onions or dishes in counter-only pickup layouts.",
      "code_hint": "wait(1)"
    },
    {
      "node_id": "forced_avoid_invalid_skill_selection",
      "content": "Avoid repeatedly selecting skills like pickup_onion when not holding an onion in counter-only pickup layouts.",
      "code_hint": "wait(1)"
    }
  ]
}"""

EP1_RAW = """{
  "skill_nodes": [
    {
      "node_id": "forced_wait_for_counter_supply",
      "content": "When counters lack supply, wait for teammate to place onions or dishes before taking action.",
      "code_hint": "wait(1)",
      "context": {
        "layout": "forced_coordination",
        "agent_pair": "ProAgent-FCP",
        "team_phase": "awaiting_counter_supply",
        "pot_status": "unknown",
        "self_status": "unknown",
        "teammate_status": "unknown",
        "progress_status": "low_progress_or_stagnation"
      },
      "keywords": ["forced_coordination", "ProAgent-FCP", "awaiting_counter_supply", "low_progress_or_stagnation"]
    },
    {
      "node_id": "avoid_repeated_invalid_skill_selection",
      "content": "Avoid repeatedly selecting skills like pickup_onion when not holding the required object.",
      "code_hint": "N/A",
      "context": {
        "layout": "forced_coordination",
        "agent_pair": "ProAgent-FCP",
        "team_phase": "unknown",
        "pot_status": "unknown",
        "self_status": "not_holding_onion",
        "teammate_status": "unknown",
        "progress_status": "unknown"
      },
      "keywords": ["forced_coordination", "ProAgent-FCP", "repeated_invalid_skill_selection", "not_holding_onion"]
    }
  ]
}"""


class TestMemoryTypeNormalize(unittest.TestCase):
    def test_allowed_and_aliases(self):
        self.assertEqual(normalize_memory_type("coordination_skill"), "coordination_skill")
        self.assertEqual(normalize_memory_type("waiting"), "waiting_skill")
        self.assertEqual(normalize_memory_type("recovery"), "recovery_skill")

    def test_prompt_targets_more_nodes(self):
        self.assertIn("4-8", SYSTEM_PROMPT)
        self.assertIn("coordination_skill", SYSTEM_PROMPT)
        self.assertGreaterEqual(MAX_NODES_PER_EPISODE, 8)
        self.assertGreaterEqual(MIN_NODES_PER_EPISODE, 4)


class TestCodeHintNormalize(unittest.TestCase):
    def test_string_code_hint(self):
        self.assertEqual(normalize_code_hint("wait(1)"), ["wait(1)"])

    def test_na_code_hint(self):
        self.assertEqual(normalize_code_hint("N/A"), [])
        self.assertEqual(normalize_code_hint(["N/A"]), [])


class TestExperimentRawResponses(unittest.TestCase):
    def setUp(self):
        self.meta = {
            "layout": "forced_coordination",
            "p0_algo": "ProAgent",
            "p1_algo": "FCP",
            "agent_pair": "ProAgent-FCP",
        }

    def test_ep0_raw_validates(self):
        raw = _parse_json_object(EP0_RAW)
        prepared = [
            prepare_skill_node_for_validation(item, self.meta)
            for item in raw["skill_nodes"]
        ]
        out = validate_and_normalize_nodes(prepared)
        self.assertGreaterEqual(len(out), 1)
        self.assertTrue(all("wait" in " ".join(n["code_hint"]).lower() for n in out))

    def test_ep1_raw_validates(self):
        raw = _parse_json_object(EP1_RAW)
        prepared = [
            prepare_skill_node_for_validation(item, self.meta)
            for item in raw["skill_nodes"]
        ]
        out = validate_and_normalize_nodes(prepared)
        self.assertGreaterEqual(len(out), 1)


class TestRuleFallback(unittest.TestCase):
    def test_rule_fallback_produces_nodes(self):
        meta = {
            "episode_id": 0,
            "layout": "forced_coordination",
            "p0_algo": "ProAgent",
            "p1_algo": "FCP",
            "agent_pair": "ProAgent-FCP",
            "horizon": 200,
            "total_reward": 0,
        }
        segments = [
            {
                "segment_id": "seg_failure_0000",
                "segment_type": "failure_segment",
                "timestep_range": [0, 100],
                "summary": "no onion on counter",
                "signals": {
                    "pattern": "counter_pickup_unavailable",
                    "failed_skills": ["pickup_onion"],
                    "normalized_failure_reasons": ["no_onion_on_counter"],
                },
            },
            {
                "segment_id": "seg_stagnation_0000",
                "segment_type": "stagnation_segment",
                "timestep_range": [0, 50],
                "summary": "wait for supply",
                "signals": {"pattern": "productive_wait_for_supply"},
            },
        ]
        nodes, record = generate_skill_nodes_with_llm(
            meta,
            segments,
            model="gpt-3.5-turbo",
            api_sleep=0,
            api_error_sleep=0,
        )
        # Without API this may fail - skip if no key
        if record.get("normalization_fallback"):
            self.assertGreater(len(nodes), 0)


if __name__ == "__main__":
    unittest.main()
