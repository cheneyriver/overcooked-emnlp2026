"""Persist and merge skill nodes across episodes (optional graph file)."""

import json
import os
from typing import Any, Dict, List, Optional

from .skill_extractor import (
    _sanitize_code_hint_for_node,
    deduplicate_nodes,
    validate_and_normalize_nodes,
)


def _sanitize_loaded_nodes(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Fix legacy graph nodes at load time (e.g. avoid nodes with pickup_onion hints)."""
    out = []
    for node in nodes or []:
        n = dict(node)
        hints = n.get("code_hint")
        if hints:
            n["code_hint"] = _sanitize_code_hint_for_node(
                n.get("node_id") or "",
                n.get("content") or "",
                list(hints) if isinstance(hints, list) else [hints],
            )
        out.append(n)
    return out


def load_skill_graph(path: str) -> Dict[str, Any]:
    if not os.path.exists(path):
        return {"nodes": [], "episodes": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("nodes", [])
    data.setdefault("edges", [])
    data.setdefault("episodes", [])
    data.setdefault("domain", {})
    data["nodes"] = _sanitize_loaded_nodes(data["nodes"])
    return data


def merge_nodes(
    existing_graph: Dict[str, Any],
    new_nodes: List[Dict[str, Any]],
    episode_id: Optional[Any] = None,
) -> Dict[str, Any]:
    nodes = list(existing_graph.get("nodes") or [])
    nodes.extend(new_nodes)
    nodes = validate_and_normalize_nodes(nodes)
    nodes = deduplicate_nodes(nodes)
    existing_graph["nodes"] = nodes
    if episode_id is not None and episode_id not in existing_graph.get("episodes", []):
        existing_graph.setdefault("episodes", []).append(episode_id)
    return existing_graph


def save_skill_graph(path: str, graph: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(graph, f, indent=2, ensure_ascii=False)
