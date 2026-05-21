"""Export per-episode skill graph evolution (nodes + edges) for one experiment run."""

from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from typing import Any, Dict, List, Optional, Tuple

from .pipeline import skill_graph_path
from .skill_graph_store import load_skill_graph, merge_nodes


GRAPH_SNAPSHOT_DIR = "skill_graph_snapshots"
LEGACY_TIMELINE_DIR = "skill_graph_timeline"
MERGED_FILENAME = "skill_graph_timeline_merged.json"
NODES_EDGES_FILENAME = "skill_graph_nodes_edges_merged.json"
FINAL_GRAPH_FILENAME = "final_skill_graph.json"


def _snapshot_dir(log_dir: str) -> str:
    return os.path.join(log_dir, GRAPH_SNAPSHOT_DIR)


def _legacy_timeline_dir(log_dir: str) -> str:
    return os.path.join(log_dir, LEGACY_TIMELINE_DIR)


def _episode_snapshot_path(log_dir: str, episode_id: int) -> str:
    return os.path.join(_snapshot_dir(log_dir), f"episode_{int(episode_id):03d}_graph.json")


def _final_graph_path(log_dir: str) -> str:
    return os.path.join(_snapshot_dir(log_dir), FINAL_GRAPH_FILENAME)


def _list_episode_extractions(log_dir: str) -> List[Tuple[int, str]]:
    pattern = re.compile(r"episode_(\d+)_skill_extraction\.json$")
    found: List[Tuple[int, str]] = []
    for name in os.listdir(log_dir):
        m = pattern.match(name)
        if m:
            found.append((int(m.group(1)), os.path.join(log_dir, name)))
    return sorted(found, key=lambda x: x[0])


def save_episode_graph_snapshot(
    log_dir: str,
    episode_id: int,
    graph_path: str,
    *,
    total_reward: Optional[float] = None,
) -> str:
    """Copy current domain graph into the experiment folder after one episode."""
    graph = load_skill_graph(graph_path)
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    os.makedirs(_snapshot_dir(log_dir), exist_ok=True)
    out_path = _episode_snapshot_path(log_dir, episode_id)
    payload = {
        "artifact_type": "skill_graph_episode_snapshot",
        "episode_id": int(episode_id),
        "total_reward": total_reward,
        "source_skill_graph_path": os.path.abspath(graph_path),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
        "episodes": graph.get("episodes") or [],
        "domain": graph.get("domain") or {},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def save_final_graph_snapshot(log_dir: str, graph_path: str) -> str:
    """Copy the final domain graph into the experiment snapshot folder."""
    graph = load_skill_graph(graph_path)
    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []
    os.makedirs(_snapshot_dir(log_dir), exist_ok=True)
    out_path = _final_graph_path(log_dir)
    payload = {
        "artifact_type": "skill_graph_final_snapshot",
        "source_skill_graph_path": os.path.abspath(graph_path),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
        "episodes": graph.get("episodes") or [],
        "domain": graph.get("domain") or {},
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return out_path


def _load_snapshots(log_dir: str) -> List[Dict[str, Any]]:
    candidates = [
        (_snapshot_dir(log_dir), re.compile(r"episode_(\d+)_graph\.json$")),
        (_legacy_timeline_dir(log_dir), re.compile(r"episode_(\d+)\.json$")),
    ]
    for directory, pattern in candidates:
        if not os.path.isdir(directory):
            continue
        snaps: List[Dict[str, Any]] = []
        for name in os.listdir(directory):
            m = pattern.match(name)
            if not m:
                continue
            path = os.path.join(directory, name)
            with open(path, encoding="utf-8") as f:
                snaps.append(json.load(f))
        if snaps:
            return sorted(snaps, key=lambda s: int(s.get("episode_id", 0)))
    return []


def _node_ids(nodes: List[Dict[str, Any]]) -> set:
    return {n.get("node_id") for n in (nodes or []) if n.get("node_id")}


def _edge_ids(edges: List[Dict[str, Any]]) -> set:
    return {e.get("edge_id") for e in (edges or []) if e.get("edge_id")}


def _delta_items(
    after: List[Dict[str, Any]],
    before: List[Dict[str, Any]],
    id_key: str,
) -> List[Dict[str, Any]]:
    before_ids = {x.get(id_key) for x in before if x.get(id_key)}
    return [x for x in after if x.get(id_key) not in before_ids]


def _build_timeline_from_snapshots(
    snapshots: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    timeline: List[Dict[str, Any]] = []
    prev_nodes: List[Dict[str, Any]] = []
    prev_edges: List[Dict[str, Any]] = []
    for snap in snapshots:
        nodes = snap.get("nodes") or []
        edges = snap.get("edges") or []
        nodes_added = _delta_items(nodes, prev_nodes, "node_id")
        edges_added = _delta_items(edges, prev_edges, "edge_id")
        timeline.append({
            "episode_id": snap.get("episode_id"),
            "total_reward": snap.get("total_reward"),
            "new_nodes": nodes_added,
            "new_node_ids": [n.get("node_id") for n in nodes_added],
            "new_edges": edges_added,
            "new_edge_ids": [e.get("edge_id") for e in edges_added],
            "node_count_after": len(nodes),
            "edge_count_after": len(edges),
            "nodes_after_episode": nodes,
            "edges_after_episode": edges,
        })
        prev_nodes = nodes
        prev_edges = edges
    return timeline


def _build_timeline_from_extractions(
    log_dir: str,
    final_graph: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Fallback when per-episode snapshots were not saved (nodes only; edges final-only)."""
    timeline: List[Dict[str, Any]] = []
    graph_acc: Dict[str, Any] = {"nodes": [], "episodes": [], "edges": []}
    for ep_id, path in _list_episode_extractions(log_dir):
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        new_nodes = (rec.get("output") or {}).get("skill_nodes") or []
        before_ids = _node_ids(graph_acc.get("nodes") or [])
        graph_acc = merge_nodes(graph_acc, new_nodes, episode_id=ep_id)
        after_nodes = graph_acc.get("nodes") or []
        nodes_added = [n for n in after_nodes if n.get("node_id") not in before_ids]
        meta = rec.get("input") or rec.get("intermediate", {}).get("episode_meta") or {}
        timeline.append({
            "episode_id": ep_id,
            "total_reward": meta.get("total_reward"),
            "new_nodes": nodes_added,
            "new_node_ids": [n.get("node_id") for n in nodes_added],
            "new_edges": [],
            "new_edge_ids": [],
            "node_count_after": len(after_nodes),
            "edge_count_after": len(final_graph.get("edges") or []),
            "nodes_after_episode": deepcopy(after_nodes),
            "edges_after_episode": [],
            "note": "edge timeline unavailable without per-episode snapshots; use --build_skill_edges and re-run, or export after new runs",
        })
    return timeline


def export_skill_graph_timeline(
    log_dir: str,
    *,
    layout: str,
    p0_algo: str,
    p1_algo: str,
    variant: Optional[dict] = None,
) -> Tuple[str, str]:
    """
    Write merged timeline JSON files into ``log_dir/skill_graph_snapshots``.

    Returns ``(timeline_merged_path, nodes_edges_only_path)``.
    """
    log_dir = os.path.abspath(log_dir)
    graph_path = skill_graph_path(
        log_dir,
        layout=layout,
        p0_algo=p0_algo,
        p1_algo=p1_algo,
        variant=variant,
    )
    final_graph = load_skill_graph(graph_path) if os.path.isfile(graph_path) else {
        "nodes": [],
        "edges": [],
        "episodes": [],
        "domain": {},
    }

    snapshots = _load_snapshots(log_dir)
    if snapshots:
        timeline = _build_timeline_from_snapshots(snapshots)
        source = "per_episode_snapshots"
    else:
        timeline = _build_timeline_from_extractions(log_dir, final_graph)
        source = "episode_skill_extraction_replay"

    merged = {
        "experiment_dir": log_dir,
        "source": source,
        "domain_skill_graph_path": os.path.abspath(graph_path) if os.path.isfile(graph_path) else None,
        "domain": final_graph.get("domain") or {},
        "episode_count": len(timeline),
        "timeline": timeline,
        "final": {
            "nodes": final_graph.get("nodes") or [],
            "edges": final_graph.get("edges") or [],
            "episodes": final_graph.get("episodes") or [],
        },
    }
    final_graph_snapshot_path = (
        save_final_graph_snapshot(log_dir, graph_path)
        if os.path.isfile(graph_path)
        else None
    )
    merged["final_graph_snapshot_path"] = final_graph_snapshot_path
    nodes_edges_only = {
        "experiment_dir": log_dir,
        "domain": merged["domain"],
        "episode_count": merged["episode_count"],
        "final_graph_snapshot_path": final_graph_snapshot_path,
        "timeline": [
            {
                "episode_id": step.get("episode_id"),
                "total_reward": step.get("total_reward"),
                "new_node_ids": step.get("new_node_ids"),
                "new_edge_ids": step.get("new_edge_ids"),
                "node_count_after": step.get("node_count_after"),
                "edge_count_after": step.get("edge_count_after"),
            }
            for step in timeline
        ],
        "final": merged["final"],
    }

    os.makedirs(_snapshot_dir(log_dir), exist_ok=True)
    merged_path = os.path.join(_snapshot_dir(log_dir), MERGED_FILENAME)
    compact_path = os.path.join(_snapshot_dir(log_dir), NODES_EDGES_FILENAME)
    with open(merged_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)
    with open(compact_path, "w", encoding="utf-8") as f:
        json.dump(nodes_edges_only, f, indent=2, ensure_ascii=False)
    return merged_path, compact_path
