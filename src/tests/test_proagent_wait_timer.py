#!/usr/bin/env python3
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proagent.wait_utils import parse_wait_duration, sync_wait_timer


class TestWaitTimerUtils(unittest.TestCase):
    def test_parse_wait_one(self):
        self.assertEqual(parse_wait_duration("wait(1)"), 1)

    def test_parse_wait_three(self):
        self.assertEqual(parse_wait_duration("wait(3)"), 3)

    def test_sync_after_guard_style_wait(self):
        agent = type("A", (), {"layout": "asymmetric_advantages", "time_to_wait": 0})()
        sync_wait_timer(agent, "wait(1)")
        self.assertEqual(agent.time_to_wait, 1)


if __name__ == "__main__":
    unittest.main()
