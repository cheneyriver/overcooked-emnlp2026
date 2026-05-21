"""Resolve skill_graph.json paths for online accumulation vs offline fixed injection."""

import os
from typing import Any, Dict, Optional

from .domain import domain_metadata, make_skill_graph_domain_id
from .pipeline import skill_graph_path


def _normalize_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    p = str(path).strip()
    if not p:
        return None
    return os.path.abspath(p)


def _is_placeholder_path(path: Optional[str]) -> bool:
    if not path:
        return False
    return "..." in str(path)


def resolve_skill_node_path(
    skill_node_path: Optional[str],
    log_dir: Optional[str],
    use_skill_node: bool,
    *,
    layout: Optional[str] = None,
    p0_algo: Optional[str] = None,
    p1_algo: Optional[str] = None,
    variant: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Resolve which skill_graph.json to load for Planner injection.

    Default: isolated domain file under experiments/skill_graph_domains/
    for (layout, p0_algo, p1_algo). User --skill_node_path overrides.
    """
    original = skill_node_path
    if not use_skill_node:
        return {
            "original_skill_node_path": original,
            "resolved_skill_node_path": None,
            "fallback_used": False,
            "path_exists": False,
            "reason": "disabled",
            "domain_id": None,
        }

    user_path = _normalize_path(original) if original and not _is_placeholder_path(original) else None
    domain_id = None
    fallback_path = None

    if layout and p0_algo and p1_algo:
        domain_id = make_skill_graph_domain_id(layout, p0_algo, p1_algo)
        try:
            fallback_path = skill_graph_path(
                log_dir,
                layout=layout,
                p0_algo=p0_algo,
                p1_algo=p1_algo,
                variant=variant,
            )
        except ValueError:
            fallback_path = None

    resolved: Optional[str] = None
    fallback_used = False
    reason = "domain_default"

    if user_path and os.path.isfile(user_path):
        resolved = user_path
        reason = "user_path"
    elif user_path and not os.path.isfile(user_path):
        fallback_used = True
        reason = "path_not_found_fallback"
        resolved = fallback_path
    else:
        fallback_used = True
        resolved = fallback_path

    path_exists = bool(resolved and os.path.isfile(resolved))
    if not path_exists and reason in (
        "domain_default",
        "path_not_found_fallback",
        "invalid_path_fallback",
    ):
        reason = "skill_graph_not_found_yet"

    return {
        "original_skill_node_path": original,
        "resolved_skill_node_path": resolved,
        "fallback_used": fallback_used,
        "path_exists": path_exists,
        "reason": reason,
        "domain_id": domain_id,
        "layout": layout,
        "p0_algo": p0_algo,
        "p1_algo": p1_algo,
    }


def infer_skill_graph_mode(path_resolution: Dict[str, Any]) -> str:
    """offline_fixed when user supplied a real existing file; else online_accumulation."""
    if path_resolution.get("reason") == "disabled":
        return "disabled"
    original = path_resolution.get("original_skill_node_path")
    if (
        original
        and not _is_placeholder_path(original)
        and not path_resolution.get("fallback_used")
        and path_resolution.get("path_exists")
    ):
        return "offline_fixed"
    return "online_accumulation"


def build_skill_node_config(
    variant: Dict[str, Any],
    log_dir: Optional[str],
    *,
    layout: Optional[str] = None,
    p0_algo: Optional[str] = None,
    p1_algo: Optional[str] = None,
) -> Dict[str, Any]:
    """Full skill-node config for manifest / ProAgent."""
    use_skill_node = bool(variant.get("use_skill_node", False))
    lay = layout or variant.get("layout")
    p0 = p0_algo or variant.get("p0")
    p1 = p1_algo or variant.get("p1")

    path_resolution = resolve_skill_node_path(
        variant.get("skill_node_path"),
        log_dir,
        use_skill_node,
        layout=lay,
        p0_algo=p0,
        p1_algo=p1,
        variant=variant,
    )
    extraction_graph_path = None
    if lay and p0 and p1:
        try:
            extraction_graph_path = skill_graph_path(
                log_dir,
                layout=lay,
                p0_algo=p0,
                p1_algo=p1,
                variant=variant,
            )
        except ValueError:
            extraction_graph_path = None
    mode = infer_skill_graph_mode(path_resolution)
    dom_meta = domain_metadata(lay, p0, p1) if lay and p0 and p1 else {}

    return {
        "use_skill_node": use_skill_node,
        "skill_injection_mode": variant.get("skill_injection_mode", "graph_context"),
        "original_skill_node_path": path_resolution.get("original_skill_node_path"),
        "resolved_skill_node_path": path_resolution.get("resolved_skill_node_path"),
        "fallback_used": path_resolution.get("fallback_used", False),
        "path_exists": path_resolution.get("path_exists", False),
        "path_resolution_reason": path_resolution.get("reason"),
        "skill_retrieval_threshold": variant.get("skill_retrieval_threshold", 0.5),
        "skill_retrieval_top_k": variant.get("skill_retrieval_top_k", 1),
        "skill_extraction_mode": variant.get("skill_extraction_mode", "llm"),
        "build_skill_edges": bool(variant.get("build_skill_edges", False)),
        "skill_edge_confidence_threshold": variant.get("skill_edge_confidence_threshold", 0.6),
        "use_skill_edges": bool(variant.get("use_skill_edges", False)),
        "skill_edge_expansion_hops": int(variant.get("skill_edge_expansion_hops", 1)),
        "skill_edge_max_expanded": int(variant.get("skill_edge_max_expanded", 4)),
        "skill_graph_mode": mode,
        "skill_graph_domain_id": path_resolution.get("domain_id") or dom_meta.get("domain_id"),
        "skill_graph_domain": dom_meta,
        "extraction_skill_graph_path": extraction_graph_path,
        "path_resolution": path_resolution,
    }
