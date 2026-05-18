#!/usr/bin/env python3
"""Minimal tests for graph-aware skill retrieval."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from skill_graph.skill_injector import format_graph_context_for_prompt
from skill_graph.skill_retriever import build_edge_adjacency, retrieve_graph_skills


def _node(node_id, **ctx_kw):
    ctx = {
        "layout": "forced_coordination",
        "agent_pair": "ProAgent-FCP",
        "team_phase": "role_switch_or_replanning",
        "pot_status": "cooking",
        "self_status": "holding_wrong_object",
        "teammate_status": "unknown_or_complementary",
        "progress_status": "low_progress_with_repeated_precondition_failure",
    }
    ctx.update(ctx_kw)
    return {
        "node_id": node_id,
        "context": ctx,
        "keywords": [node_id, ctx["layout"], ctx["team_phase"]],
        "content": f"Content for {node_id}",
        "code_hint": ["place_obj_on_counter", "pickup_onion"],
    }


def _edge(source, target, edge_type, confidence=0.8):
    return {
        "edge_id": f"edge__{source}__{edge_type}__{target}",
        "source": source,
        "target": target,
        "edge_type": edge_type,
        "confidence": confidence,
        "evidence": {},
    }


class TestGraphRetrieval(unittest.TestCase):
    def test_no_edges_fallback(self):
        graph = {"nodes": [_node("seed_skill")], "edges": []}
        ctx = graph["nodes"][0]["context"]
        result = retrieve_graph_skills(
            graph, ctx, graph["nodes"][0]["keywords"],
            use_edges=True, threshold=0.0, trigger_first=False,
        )
        self.assertFalse(result["graph_aware"])
        self.assertTrue(result["selected_nodes"])

    def test_prerequisite_expansion(self):
        shared = dict(
            self_status="holding_onion",
            team_phase="onion_collection",
            progress_status="normal_progress",
            pot_status="has_1_onion",
        )
        prereq = _node("recover_prereq", **shared)
        target = _node("pipeline_target", **shared)
        graph = {
            "nodes": [prereq, target],
            "edges": [_edge("recover_prereq", "pipeline_target", "prerequisite")],
        }
        result = retrieve_graph_skills(
            graph, target["context"], target["keywords"],
            use_edges=True, threshold=0.0, trigger_first=False,
        )
        ids = {s["node_id"] for s in result["selected_nodes"]}
        self.assertIn("recover_prereq", ids)
        roles = {s["node_id"]: s["role"] for s in result["selected_nodes"]}
        self.assertEqual(roles.get("recover_prereq"), "prerequisite")

    def test_graph_context_format(self):
        node_a = _node("current_skill")
        selected = [
            {"node": node_a, "node_id": "current_skill", "role": "current", "why_selected": "seed", "relation_type": "seed"},
        ]
        text = format_graph_context_for_prompt(selected, node_a["context"])
        self.assertIn("Current matched skill", text)


if __name__ == "__main__":
    unittest.main()
