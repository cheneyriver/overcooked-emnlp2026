"""Run skill-node extraction after each episode and merge into experiment skill_graph.json."""

import json
import os
from typing import Any, Dict, Optional, Tuple  # noqa: F401 used by skill_graph_path

from .domain import (
    ensure_graph_domain,
    skill_graph_path_for_domain,
)
from .skill_extractor import extract_skill_nodes_from_episode
from .skill_graph_store import load_skill_graph, merge_nodes, save_skill_graph


def skill_graph_path(
    log_dir: Optional[str] = None,
    *,
    layout: Optional[str] = None,
    p0_algo: Optional[str] = None,
    p1_algo: Optional[str] = None,
    variant: Optional[dict] = None,
) -> str:
    """
    Path to skill_graph.json for the current domain.

    When layout + p0_algo + p1_algo are given, uses isolated persistent store:
      experiments/skill_graph_domains/<layout>__<p0>__<p1>/skill_graph.json

    Legacy fallback (no domain): log_dir/skill_graph.json
    """
    if layout and p0_algo and p1_algo:
        return skill_graph_path_for_domain(
            layout,
            p0_algo,
            p1_algo,
            variant=variant,
            log_dir=log_dir,
        )
    if log_dir:
        return os.path.join(log_dir, "skill_graph.json")
    raise ValueError("skill_graph_path requires (layout, p0_algo, p1_algo) or log_dir")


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
    """Structured I/O record for Skill Node Extraction."""
    meta = result.get("metadata") or {}
    extraction_mode = result.get("extraction_mode") or "llm"
    uses_llm = extraction_mode == "llm"
    if uses_llm:
        extraction_method = "llm_case_memory"
        component_role = (
            "Rule-based log compression into candidate_segments; LLM reads segments "
            "and writes case-based skill_nodes (context, keywords, content, code_hint)"
        )
    else:
        extraction_method = "rule_based_case_memory"
        component_role = (
            "Compress episode logs into candidate_segments, then emit case-based "
            "skill_nodes via fixed SKILL_SPECS templates (ablation only)"
        )
    return {
        "episode_id": result.get("episode_id"),
        "extraction_mode": extraction_mode,
        "extraction_method": extraction_method,
        "component_role": component_role,
        "uses_llm": uses_llm,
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
        "llm_extraction": result.get("llm_extraction"),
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
    *,
    layout: Optional[str] = None,
    p0_algo: Optional[str] = None,
    p1_algo: Optional[str] = None,
    variant: Optional[dict] = None,
    extraction_mode: str = "llm",
    gpt_model: str = "gpt-3.5-turbo",
    api_sleep: float = 1.0,
    api_error_sleep: float = 5.0,
) -> Tuple[Dict[str, Any], str, str, Dict[str, Any]]:
    """
    Extract per-episode skill nodes, write skill_nodes_episode_XXX.json,
    episode_XXX_skill_extraction.json, and merge into the domain skill_graph.json.

    Graph is isolated per (layout, p0_algo, p1_algo); different layout or opponent
    uses a separate file under experiments/skill_graph_domains/.

    Returns (extraction_result, per_episode_nodes_path, merged_graph_path, extraction_record).
    """
    result = extract_skill_nodes_from_episode(
        summary_path=summary_path,
        raw_trace_path=raw_trace_path,
        extraction_mode=extraction_mode,
        gpt_model=gpt_model,
        api_sleep=api_sleep,
        api_error_sleep=api_error_sleep,
    )
    eid = result.get("episode_id")
    nodes_path = os.path.join(
        log_dir,
        f"skill_nodes_episode_{int(eid) if eid is not None else 0:03d}.json",
    )

    meta = result.get("metadata") or {}
    lay = layout or meta.get("layout")
    p0 = p0_algo or meta.get("p0_algo")
    p1 = p1_algo or meta.get("p1_algo")
    if not (lay and p0 and p1):
        raise ValueError(
            "update_experiment_skill_graph requires layout, p0_algo, p1_algo "
            "(or metadata in extraction result)"
        )
    graph_path = skill_graph_path(
        log_dir,
        layout=lay,
        p0_algo=p0,
        p1_algo=p1,
        variant=variant,
    )
    graph = load_skill_graph(graph_path)
    graph = ensure_graph_domain(graph, lay, p0, p1)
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
