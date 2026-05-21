#!/usr/bin/env python3
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from proagent.layout_player_functions import (
    format_layout_function_prompt,
    should_use_layout_functions,
)


class TestLayoutPlayerFunctions(unittest.TestCase):
    def test_forced_coordination_p0_wait_rule(self):
        p = format_layout_function_prompt("forced_coordination", 0)
        self.assertIn("wait(1)", p)
        self.assertIn("no onion", p.lower())
        self.assertIn("CANNOT", p)

    def test_forced_coordination_p1_supply(self):
        p = format_layout_function_prompt("forced_coordination", 1)
        self.assertIn("place_obj_on_counter", p)
        self.assertIn("pickup_onion", p)

    def test_layout_functions_used_for_dual_proagent(self):
        self.assertTrue(
            should_use_layout_functions(
                layout="forced_coordination",
                p0_algo="ProAgent",
                p1_algo="ProAgent",
            )
        )

    def test_layout_functions_skipped_for_non_dual(self):
        self.assertFalse(
            should_use_layout_functions(
                layout="forced_coordination",
                p0_algo="ProAgent",
                p1_algo="FCP",
            )
        )

    def test_layout_functions_disabled_when_flag_false(self):
        self.assertFalse(
            should_use_layout_functions(
                layout="forced_coordination",
                p0_algo="ProAgent",
                p1_algo="ProAgent",
                use_layout_functions=False,
            )
        )


if __name__ == "__main__":
    unittest.main()
