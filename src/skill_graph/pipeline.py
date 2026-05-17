"""Run skill-node extraction after each episode and merge into experiment skill_graph.json."""

import json
import os
from typing import Any, Dict, Optional, Tuple

from .skill_extractor import extract_skill_nodes_from_episode
from .skill_graph_store import load_skill_graph, merge_nodes, save_skill_graph


def skill_graph_path(log_dir: str) -> str:
    return os.path.join(log_dir, "skill_graph.json")


def _skill_extraction_path(log_dir: str, episode_id: Any) -> str:
    eid = int(episode_id) if episode_id is not None else 0
    return os.path.join(log_dir, f"episode_{eid:03d}_skill_extraction.json")


def build_extraction_record(
    result: Dict[str, Any],
    summary_path: str,
    raw_trace_path: Optional[str],
    nodes_path: str,
    graph_path: str,
) -> Dict[str, Any]:
    """Structured I/O record for Skill Node Extraction (no LLM; rule-based)."""
    meta = result.get("metadata") or {}
    return {
        "episode_id": result.get("episode_id"),
        "extraction_method": "rule_based_case_memory",
        "component_role": (
            "Compress episode logs into candidate_segments, then emit case-based "
            "skill_nodes (context, keywords, content, code_hint) for future retrieval"
        ),
        "uses_llm": False,
        "input": {
            "summary_path": summary_path,
            "raw_trace_path": raw_trace_path,
            "layout": meta.get("layout"),
            "p0_algo": meta.get("p0_algo"),
            "p1_algo": meta.get("p1_algo"),
            "horizon": meta.get("horizon"),
            "total_reward": meta.get("total_reward"),
        },
        "intermediate": {
            "episode_meta": {
                "episode_id": result.get("episode_id"),
                "layout": meta.get("layout"),
                "p0_algo": meta.get("p0_algo"),
                "p1_algo": meta.get("p1_algo"),
                "horizon": meta.get("horizon"),
                "total_reward": meta.get("total_reward"),
            },
            "candidate_segments": result.get("candidate_segments") or [],
            "segment_count": len(result.get("candidate_segments") or []),
        },
        "output": {
            "skill_nodes": result.get("skill_nodes") or [],
            "skill_node_count": len(result.get("skill_nodes") or []),
            "skill_nodes_path": nodes_path,
            "skill_graph_path": graph_path,
        },
    }


def update_experiment_skill_graph(
    log_dir: str,
    summary_path: str,
    raw_trace_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, str, Dict[str, Any]]:
    """
    Extract per-episode skill nodes, write skill_nodes_episode_XXX.json,
    episode_XXX_skill_extraction.json, and merge into log_dir/skill_graph.json.

    Returns (extraction_result, per_episode_nodes_path, merged_graph_path, extraction_record).
    """
    result = extract_skill_nodes_from_episode(
        summary_path=summary_path,
        raw_trace_path=raw_trace_path,
    )
    eid = result.get("episode_id")
    nodes_path = os.path.join(
        log_dir,
        f"skill_nodes_episode_{int(eid) if eid is not None else 0:03d}.json",
    )

    graph_path = skill_graph_path(log_dir)
    graph = load_skill_graph(graph_path)
    graph = merge_nodes(graph, result.get("skill_nodes") or [], episode_id=eid)
    save_skill_graph(graph_path, graph)

    extraction_record = build_extraction_record(
        result=result,
        summary_path=summary_path,
        raw_trace_path=raw_trace_path,
        nodes_path=nodes_path,
        graph_path=graph_path,
    )
    extraction_path = _skill_extraction_path(log_dir, eid)
    with open(extraction_path, "w", encoding="utf-8") as f:
        json.dump(extraction_record, f, indent=2, ensure_ascii=False)
    extraction_record["output"]["skill_extraction_path"] = extraction_path

    return result, nodes_path, graph_path, extraction_record
