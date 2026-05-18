#!/usr/bin/env python3
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skill_graph.domain import (
    graph_matches_domain,
    make_skill_graph_domain_id,
    skill_graph_path_for_domain,
)
from skill_graph.pipeline import skill_graph_path
from skill_graph.skill_path import resolve_skill_node_path


class TestSkillGraphDomain(unittest.TestCase):
    def test_domain_id_differs_by_layout_and_pair(self):
        a = make_skill_graph_domain_id("cramped_room", "ProAgent", "SP")
        b = make_skill_graph_domain_id("forced_coordination", "ProAgent", "SP")
        c = make_skill_graph_domain_id("cramped_room", "ProAgent", "FCP")
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(b, c)

    def test_isolated_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["TEST_DOMAIN"] = tmp
            v = {"skill_graph_domains_root": tmp}
            p1 = skill_graph_path(
                None,
                layout="cramped_room",
                p0_algo="ProAgent",
                p1_algo="SP",
                variant=v,
            )
            p2 = skill_graph_path(
                None,
                layout="forced_coordination",
                p0_algo="ProAgent",
                p1_algo="SP",
                variant=v,
            )
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.endswith("skill_graph.json"))
            self.assertIn("cramped_room__ProAgent__SP", p1)

    def test_resolve_uses_domain_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            v = {"skill_graph_domains_root": tmp}
            res = resolve_skill_node_path(
                None,
                "/any/log",
                True,
                layout="cramped_room",
                p0_algo="ProAgent",
                p1_algo="SP",
                variant=v,
            )
            self.assertIn("cramped_room__ProAgent__SP", res["resolved_skill_node_path"] or "")
            self.assertEqual(res["domain_id"], "cramped_room__ProAgent__SP")

    def test_graph_domain_mismatch(self):
        graph = {
            "domain": {
                "domain_id": "a__ProAgent__SP",
                "layout": "a",
                "p0_algo": "ProAgent",
                "p1_algo": "SP",
            },
            "nodes": [{"node_id": "n1"}],
        }
        self.assertFalse(graph_matches_domain(graph, "b", "ProAgent", "SP"))


if __name__ == "__main__":
    unittest.main()
