#!/usr/bin/env python3
"""Merge scattered ProAgent×ProAgent 400×5 skill-graph runs into one folder per layout."""

from __future__ import annotations

import json
import os
import shutil
from glob import glob
from typing import Dict, List, Optional, Tuple

SRC_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "experiments")
DEST_ROOT = os.path.join(SRC_ROOT, "experiment_with_skill_graph")

# layout -> episode_id -> source directory (relative to SRC_ROOT)
MERGE_PLAN: Dict[str, Dict[int, str]] = {
    "cramped_room": {
        0: "cramped_room_400_ProAgent_ProAgent_5numep",
        1: "20260520184445_cramped_room_400_ProAgent_ProAgent_5numep",
        2: "20260520184445_cramped_room_400_ProAgent_ProAgent_5numep",
        3: "20260520184445_cramped_room_400_ProAgent_ProAgent_5numep",
        4: "20260520184445_cramped_room_400_ProAgent_ProAgent_5numep",
    },
    "asymmetric_advantages": {
        0: "asymmetric_advantages_400_ProAgent_ProAgent_5numep",
        1: "T_asymmetric_advantages_400_ProAgent_ProAgent_5numep",
        2: "T_asymmetric_advantages_400_ProAgent_ProAgent_5numep",
        3: "20260520184510_asymmetric_advantages_400_ProAgent_ProAgent_5numep",
        4: "20260520184510_asymmetric_advantages_400_ProAgent_ProAgent_5numep",
    },
    "coordination_ring": {
        0: "T_coordination",
        1: "T_coordination",
        2: "T_coordination",
        3: "T_coordination",
        4: "T_coordination",
    },
    "forced_coordination": {
        0: "forced_coordination_400_ProAgent_ProAgent_5numep",
        1: "20260520185229_forced_coordination_400_ProAgent_ProAgent_5numep",
        2: "20260520185229_forced_coordination_400_ProAgent_ProAgent_5numep",
        3: "20260520185229_forced_coordination_400_ProAgent_ProAgent_5numep",
        4: "20260520185229_forced_coordination_400_ProAgent_ProAgent_5numep",
    },
    "counter_circuit": {
        0: "counter_circuit_400_ProAgent_ProAgent_5numep",
        1: "T_counter_circuit_400_ProAgent_ProAgent_5numep",
        2: "T_counter_circuit_400_ProAgent_ProAgent_5numep",
        3: "20260520190608_counter_circuit_400_ProAgent_ProAgent_5numep",
        4: "20260520190608_counter_circuit_400_ProAgent_ProAgent_5numep",
    },
}

EPISODE_SUFFIXES = [
    "summary.json",
    "component_trace.jsonl",
    "llm_io.jsonl",
    "skill_extraction.json",
]
EPISODE_OPTIONAL = [
    "raw_trace.jsonl",
    "belief_trace.jsonl",
]


def _reward_from_summary(path: str) -> Optional[int]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return (data.get("outcome") or {}).get("total_reward")


def _copy_episode(src_dir: str, dest_dir: str, episode_id: int) -> List[str]:
    tag = f"{episode_id:03d}"
    copied: List[str] = []
    for suffix in EPISODE_SUFFIXES:
        name = f"episode_{tag}_{suffix}"
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest_dir, name))
            copied.append(name)
    for suffix in EPISODE_OPTIONAL:
        name = f"episode_{tag}_{suffix}"
        src = os.path.join(src_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(dest_dir, name))
            copied.append(name)
    nodes = f"skill_nodes_episode_{tag}.json"
    src_nodes = os.path.join(src_dir, nodes)
    if os.path.isfile(src_nodes):
        shutil.copy2(src_nodes, os.path.join(dest_dir, nodes))
        copied.append(nodes)
    return copied


def _write_results(dest_dir: str, rewards: List[int]) -> str:
    path = os.path.join(dest_dir, "results_5_400_gpt-5.1_l2-ap_recent_k_1.json")
    payload = {
        "input": {
            "layout": os.path.basename(dest_dir).replace("skill_graph_", ""),
            "p0": "ProAgent",
            "p1": "ProAgent",
            "horizon": 400,
            "episode": 5,
            "gpt_model": "gpt-5.1",
            "prompt_level": "l2-ap",
            "belief_revision": False,
            "planner_io": False,
            "skill_graph": True,
            "use_skill_node": True,
            "skill_injection_mode": "graph_context",
            "use_skill_edges": True,
            "build_skill_edges": True,
            "lite_scoring": True,
            "lite_planner_io": True,
            "log_dir": dest_dir,
            "note": "consolidated from multiple experiment folders",
        },
        "raw_results": rewards,
        "mean_result": sum(rewards) / len(rewards) if rewards else 0,
        "consolidation_sources": None,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=4, ensure_ascii=False)
    return path


def consolidate_layout(layout: str, episode_sources: Dict[int, str]) -> Dict:
    dest_name = f"skill_graph_{layout}"
    dest_dir = os.path.join(DEST_ROOT, dest_name)
    if os.path.isdir(dest_dir):
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir, exist_ok=True)

    sources_log: Dict[str, str] = {}
    rewards: List[int] = []

    for eid in sorted(episode_sources):
        rel = episode_sources[eid]
        src_dir = os.path.join(SRC_ROOT, rel)
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"missing source for {layout} ep{eid}: {src_dir}")
        summary = os.path.join(src_dir, f"episode_{eid:03d}_summary.json")
        if not os.path.isfile(summary):
            raise FileNotFoundError(f"missing summary: {summary}")
        _copy_episode(src_dir, dest_dir, eid)
        sources_log[f"episode_{eid:03d}"] = rel
        r = _reward_from_summary(summary)
        if r is not None:
            rewards.append(int(r))

    _write_results(dest_dir, rewards)

    manifest_path = os.path.join(dest_dir, "consolidation_manifest.json")
    manifest = {
        "layout": layout,
        "dest_dir": dest_dir,
        "episode_sources": sources_log,
        "raw_results": rewards,
        "mean_result": sum(rewards) / len(rewards) if rewards else 0,
    }
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    # Copy domain skill graph snapshot if present
    domain_graph = os.path.join(
        SRC_ROOT,
        "skill_graph_domains",
        f"{layout}__ProAgent__ProAgent",
        "skill_graph.json",
    )
    if os.path.isfile(domain_graph):
        shutil.copy2(
            domain_graph,
            os.path.join(dest_dir, "skill_graph_domain_ProAgent_ProAgent.json"),
        )

    return manifest


def main() -> None:
    os.makedirs(DEST_ROOT, exist_ok=True)
    index: Dict[str, Dict] = {}
    for layout, plan in MERGE_PLAN.items():
        print(f"[consolidate] {layout} -> skill_graph_{layout}")
        index[layout] = consolidate_layout(layout, plan)
        print(
            f"  episodes=5 mean={index[layout]['mean_result']} "
            f"rewards={index[layout]['raw_results']}"
        )

    index_path = os.path.join(DEST_ROOT, "INDEX.json")
    with open(index_path, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)
    print(f"\nDone. Output: {DEST_ROOT}")
    print(f"Index: {index_path}")


if __name__ == "__main__":
    main()
