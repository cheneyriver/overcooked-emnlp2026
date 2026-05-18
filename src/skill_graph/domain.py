"""Skill graph domain isolation: one evolving graph per (layout, p0_algo, p1_algo)."""

import os
import re
from typing import Any, Dict, Optional, Tuple

# Persistent domain graphs live under src/experiments/skill_graph_domains/
_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_SKILL_GRAPH_DOMAINS_ROOT = os.path.join(_SRC_DIR, "experiments", "skill_graph_domains")


def _sanitize_token(value: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(value or "unknown").strip())
    return s.strip("_") or "unknown"


def make_skill_graph_domain_id(
    layout: str,
    p0_algo: str,
    p1_algo: str,
) -> str:
    """Stable id: layout + ordered agent algorithms (P0-P1)."""
    return "__".join([
        _sanitize_token(layout),
        _sanitize_token(p0_algo),
        _sanitize_token(p1_algo),
    ])


def make_agent_pair_label(p0_algo: str, p1_algo: str) -> str:
    return f"{p0_algo}-{p1_algo}"


def skill_graph_domains_root(
    variant: Optional[Dict[str, Any]] = None,
    log_dir: Optional[str] = None,
) -> str:
    """
    Root directory for isolated domain graphs.

    Override with variant['skill_graph_domains_root'] if set.
    """
    if variant and variant.get("skill_graph_domains_root"):
        root = os.path.abspath(str(variant["skill_graph_domains_root"]))
    else:
        root = DEFAULT_SKILL_GRAPH_DOMAINS_ROOT
    os.makedirs(root, exist_ok=True)
    return root


def skill_graph_domain_dir(
    layout: str,
    p0_algo: str,
    p1_algo: str,
    *,
    domains_root: Optional[str] = None,
    variant: Optional[Dict[str, Any]] = None,
    log_dir: Optional[str] = None,
) -> str:
    """Directory for one domain; created if missing."""
    root = domains_root or skill_graph_domains_root(variant, log_dir)
    domain_id = make_skill_graph_domain_id(layout, p0_algo, p1_algo)
    path = os.path.join(root, domain_id)
    os.makedirs(path, exist_ok=True)
    return path


def skill_graph_path_for_domain(
    layout: str,
    p0_algo: str,
    p1_algo: str,
    *,
    domains_root: Optional[str] = None,
    variant: Optional[Dict[str, Any]] = None,
    log_dir: Optional[str] = None,
) -> str:
    """Absolute path to skill_graph.json for this (layout, p0, p1) domain."""
    return os.path.join(
        skill_graph_domain_dir(
            layout,
            p0_algo,
            p1_algo,
            domains_root=domains_root,
            variant=variant,
            log_dir=log_dir,
        ),
        "skill_graph.json",
    )


def domain_metadata(
    layout: str,
    p0_algo: str,
    p1_algo: str,
) -> Dict[str, Any]:
    return {
        "layout": layout,
        "p0_algo": p0_algo,
        "p1_algo": p1_algo,
        "agent_pair": make_agent_pair_label(p0_algo, p1_algo),
        "domain_id": make_skill_graph_domain_id(layout, p0_algo, p1_algo),
    }


def graph_matches_domain(
    graph: Dict[str, Any],
    layout: str,
    p0_algo: str,
    p1_algo: str,
) -> bool:
    """Reject merge/load when stored domain does not match current run."""
    dom = graph.get("domain") or {}
    if not dom:
        return True
    expected_id = make_skill_graph_domain_id(layout, p0_algo, p1_algo)
    if dom.get("domain_id") and dom.get("domain_id") != expected_id:
        return False
    if dom.get("layout") and dom.get("layout") != layout:
        return False
    if dom.get("p0_algo") and dom.get("p0_algo") != p0_algo:
        return False
    if dom.get("p1_algo") and dom.get("p1_algo") != p1_algo:
        return False
    return True


def ensure_graph_domain(
    graph: Dict[str, Any],
    layout: str,
    p0_algo: str,
    p1_algo: str,
) -> Dict[str, Any]:
    """Attach domain block; reset graph if domain changed (safety)."""
    meta = domain_metadata(layout, p0_algo, p1_algo)
    if graph.get("domain") and not graph_matches_domain(graph, layout, p0_algo, p1_algo):
        graph = {"nodes": [], "edges": [], "episodes": []}
    graph.setdefault("nodes", [])
    graph.setdefault("edges", [])
    graph.setdefault("episodes", [])
    graph["domain"] = meta
    return graph
