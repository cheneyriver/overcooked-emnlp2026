"""Run skill-node extraction after each episode and merge into experiment skill_graph.json."""

import os
from typing import Any, Dict, Optional, Tuple

from .skill_extractor import extract_skill_nodes_from_episode
from .skill_graph_store import load_skill_graph, merge_nodes, save_skill_graph


def skill_graph_path(log_dir: str) -> str:
    return os.path.join(log_dir, "skill_graph.json")


def update_experiment_skill_graph(
    log_dir: str,
    summary_path: str,
    raw_trace_path: Optional[str] = None,
) -> Tuple[Dict[str, Any], str, str]:
    """
    Extract per-episode skill nodes, write skill_nodes_episode_XXX.json,
    and merge nodes into log_dir/skill_graph.json.

    Returns (extraction_result, per_episode_nodes_path, merged_graph_path).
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
    return result, nodes_path, graph_path
