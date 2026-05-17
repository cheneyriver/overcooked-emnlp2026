"""Resolve skill_graph.json paths for online accumulation vs offline fixed injection."""

import os
from typing import Any, Dict, Optional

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
) -> Dict[str, Any]:
    """
    Resolve which skill_graph.json to load for Planner injection.

    Returns dict with original_skill_node_path, resolved_skill_node_path,
    fallback_used, path_exists, reason.
    """
    original = skill_node_path
    if not use_skill_node:
        return {
            "original_skill_node_path": original,
            "resolved_skill_node_path": None,
            "fallback_used": False,
            "path_exists": False,
            "reason": "disabled",
        }

    log_dir_abs = _normalize_path(log_dir) if log_dir else None
    fallback_path = skill_graph_path(log_dir_abs) if log_dir_abs else None
    user_path = _normalize_path(original) if original and not _is_placeholder_path(original) else None

    resolved: Optional[str] = None
    fallback_used = False
    reason = "default_log_dir"

    if user_path and os.path.isfile(user_path):
        resolved = user_path
        fallback_used = False
        reason = "user_path"
    else:
        if original and _is_placeholder_path(original):
            fallback_used = True
            reason = "invalid_path_fallback"
        elif original and user_path and not os.path.isfile(user_path):
            fallback_used = True
            reason = "path_not_found_fallback"
        elif original is None:
            fallback_used = True
            reason = "default_log_dir"
        else:
            fallback_used = True
            reason = "default_log_dir"
        resolved = fallback_path

    path_exists = bool(resolved and os.path.isfile(resolved))
    if not path_exists:
        if reason in ("default_log_dir", "invalid_path_fallback", "path_not_found_fallback"):
            reason = "skill_graph_not_found_yet"
        elif reason == "user_path":
            reason = "path_not_found"

    return {
        "original_skill_node_path": original,
        "resolved_skill_node_path": resolved,
        "fallback_used": fallback_used,
        "path_exists": path_exists,
        "reason": reason,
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
) -> Dict[str, Any]:
    """Full skill-node config for manifest / ProAgent (resolved once at experiment start)."""
    use_skill_node = bool(variant.get("use_skill_node", True))
    path_resolution = resolve_skill_node_path(
        variant.get("skill_node_path"),
        log_dir,
        use_skill_node,
    )
    log_dir_abs = _normalize_path(log_dir) if log_dir else None
    extraction_graph_path = skill_graph_path(log_dir_abs) if log_dir_abs else None
    mode = infer_skill_graph_mode(path_resolution)

    return {
        "use_skill_node": use_skill_node,
        "skill_injection_mode": variant.get("skill_injection_mode", "content_code_hint"),
        "original_skill_node_path": path_resolution.get("original_skill_node_path"),
        "resolved_skill_node_path": path_resolution.get("resolved_skill_node_path"),
        "fallback_used": path_resolution.get("fallback_used", False),
        "path_exists": path_resolution.get("path_exists", False),
        "path_resolution_reason": path_resolution.get("reason"),
        "skill_retrieval_threshold": variant.get("skill_retrieval_threshold", 0.5),
        "skill_retrieval_top_k": variant.get("skill_retrieval_top_k", 1),
        "skill_extraction_mode": variant.get("skill_extraction_mode", "llm"),
        "skill_graph_mode": mode,
        "extraction_skill_graph_path": extraction_graph_path,
        "path_resolution": path_resolution,
    }
