#!/usr/bin/env python3
"""Tests for counter-relay segment extraction from skill_timeline."""

import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skill_graph.extract_segments import (
    _completed_in_timeline_window,
    _is_counter_relay_window,
    extract_candidate_segments,
    extract_relay_segments,
    extract_reward_segments,
)


def _synthetic_counter_circuit_summary():
    """Minimal timeline mimicking ep1 first delivery with counter relay."""
    timeline = []
    events = [
        (50, [], "place_obj_on_counter", "pickup_dish"),
        (58, ["pickup_dish", "place_dish_on_counter"], "pickup_dish", "place_obj_on_counter"),
        (59, ["pickup_dish"], "place_obj_on_counter", "pickup_dish"),
        (60, ["place_dish_on_counter"], "place_obj_on_counter", "place_obj_on_counter"),
        (65, ["pickup_dish"], "pickup_dish", "wait(1)"),
        (76, [None, "deliver_soup"], "fill_dish_with_soup", "deliver_soup"),
    ]
    for ts, comp, p0, p1 in events:
        timeline.append(
            {
                "timestep": ts,
                "player_0_current_ml_action": p0,
                "player_1_current_ml_action": p1,
                "completed_ml_actions": comp,
            }
        )
    return {
        "metadata": {"layout": "counter_circuit", "horizon": 200},
        "outcome": {"total_reward": 80},
        "skill_timeline": timeline,
        "proagent_logs": {},
        "failure_events": [],
    }


class TestCounterRelaySegments(unittest.TestCase):
    def test_timeline_window_includes_place_and_pickup(self):
        summary = _synthetic_counter_circuit_summary()
        window = _completed_in_timeline_window(summary["skill_timeline"], 56, 81)
        self.assertIn("place_obj_on_counter", window)
        self.assertIn("pickup_dish", window)
        self.assertTrue(_is_counter_relay_window(window))

    def test_reward_segment_not_deliver_only(self):
        summary = _synthetic_counter_circuit_summary()
        segs = extract_reward_segments(summary, None)
        self.assertGreaterEqual(len(segs), 1)
        sig = segs[0]["signals"]
        actions = sig["completed_ml_actions"]
        self.assertIn("place_obj_on_counter", actions)
        self.assertIn("pickup_dish", actions)
        self.assertIn(
            sig["pattern"],
            ("counter_relay_before_delivery", "dish_fill_then_delivery"),
        )
        self.assertIn("relay", segs[0]["summary"].lower())

    def test_relay_segment_emitted(self):
        summary = _synthetic_counter_circuit_summary()
        relay = extract_relay_segments(summary)
        self.assertEqual(len(relay), 1)
        self.assertEqual(relay[0]["segment_type"], "relay_segment")
        self.assertEqual(relay[0]["signals"]["pattern"], "counter_relay_handoff")
        self.assertIn("place_obj_on_counter", relay[0]["signals"]["completed_ml_actions"])

    def test_real_episode_001_summary_if_present(self):
        path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "test_entropy",
            "counter_circuit_200_ProAgent_ProAgent_2ep",
            "episode_001_summary.json",
        )
        if not os.path.isfile(path):
            self.skipTest("episode_001_summary.json not in workspace")
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
        segs = extract_candidate_segments(summary, None)
        types = {s["segment_type"] for s in segs}
        self.assertIn("relay_segment", types)
        relay = [s for s in segs if s["segment_type"] == "relay_segment"][0]
        self.assertIn("place_obj_on_counter", relay["summary"])
        reward_with_relay = [
            s
            for s in segs
            if s["segment_type"] == "reward_segment"
            and "place_obj_on_counter" in (s.get("signals") or {}).get("completed_ml_actions", [])
        ]
        self.assertGreaterEqual(len(reward_with_relay), 1)


if __name__ == "__main__":
    unittest.main()
