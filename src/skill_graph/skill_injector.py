"""Format and attach retrieved skill nodes to Planner user prompts."""

import random
from typing import Any, Dict, List, Optional, Tuple

from .skill_environment import (
    augment_context_with_environment,
    build_state_prompt_for_agent,
)
from .skill_retriever import (
    build_current_keywords,
    build_current_skill_context,
    build_recent_info_from_agent,
    load_skill_nodes,
    retrieve_skill_node,
)

INJECTION_MODES = frozenset({"none", "content_only", "content_code_hint", "random_node"})


def format_skill_memory_for_prompt(
    node: Dict[str, Any],
    score: Optional[float] = None,
    mode: str = "content_code_hint",
) -> str:
    """Return text block for Planner user prompt (content + optional code hints)."""
    content = (node.get("content") or "").strip()
    lines = [
        "Relevant past skill memory:",
        "The current situation is similar to a previous skill case.",
        "",
        "Skill content:",
        content,
    ]
    if mode == "content_code_hint":
        hints = [str(h).strip() for h in (node.get("code_hint") or []) if str(h).strip()]
        if hints:
            lines.append("")
            lines.append("Code hint:")
            for h in hints:
                lines.append(f"- {h}")
    lines.append("")
    lines.append(
        "Use this as a reference for choosing your next middle-level action. "
        "Only follow it if the current held object, pot status, and teammate behavior make it feasible."
    )
    return "\n".join(lines)


def _base_skill_retrieval_log(
    enabled: bool,
    mode: str,
    path_resolution: Optional[Dict[str, Any]] = None,
    loaded_count: int = 0,
) -> Dict[str, Any]:
    pr = path_resolution or {}
    log: Dict[str, Any] = {
        "enabled": bool(enabled),
        "mode": mode,
        "original_skill_node_path": pr.get("original_skill_node_path"),
        "resolved_skill_node_path": pr.get("resolved_skill_node_path"),
        "fallback_used": pr.get("fallback_used", False),
        "loaded_skill_nodes_count": int(loaded_count),
        "current_context": None,
        "current_keywords": [],
        "retrieved_node_id": None,
        "retrieval_score": 0.0,
        "injected": False,
        "injected_text": None,
        "trigger_tag": None,
        "supply_phase": None,
    }
    return log


def run_skill_retrieval_and_injection(
    agent: Any,
    state: Any,
    *,
    enabled: bool,
    skill_nodes: List[Dict[str, Any]],
    injection_mode: str = "content_code_hint",
    top_k: int = 1,
    threshold: float = 0.5,
    layout: Optional[str] = None,
    agent_pair: Optional[str] = None,
    path_resolution: Optional[Dict[str, Any]] = None,
    loaded_skill_nodes_count: Optional[int] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Retrieve top skill node and build injection block + log dict.

    Returns (injection_suffix, skill_retrieval_log).
    injection_suffix is empty when not injected (prepend with newlines when attaching).
    """
    mode = injection_mode if injection_mode in INJECTION_MODES else "content_code_hint"
    loaded_count = (
        int(loaded_skill_nodes_count)
        if loaded_skill_nodes_count is not None
        else len(skill_nodes or [])
    )
    log = _base_skill_retrieval_log(enabled, mode, path_resolution, loaded_count)

    if not enabled:
        log["reason"] = "disabled"
        return "", log
    if mode == "none":
        log["reason"] = "mode_none"
        return "", log
    if not skill_nodes:
        pr_reason = (path_resolution or {}).get("reason")
        if pr_reason == "skill_graph_not_found_yet":
            log["reason"] = "skill_graph_not_found_yet"
        elif loaded_count == 0:
            log["reason"] = "no_skill_nodes_loaded"
        else:
            log["reason"] = "no_skill_nodes_loaded"
        return "", log

    recent_info = build_recent_info_from_agent(agent, state)
    current_context = build_current_skill_context(
        state=state,
        agent_id=agent.agent_index,
        layout=layout or agent.layout,
        agent_pair=agent_pair or getattr(agent, "skill_agent_pair", "unknown-unknown"),
        mdp=getattr(agent, "mdp", None),
        pot_id_to_pos=getattr(agent, "pot_id_to_pos", None),
        recent_info=recent_info,
    )
    current_context["_timestep"] = recent_info.get("timestep")
    state_prompt = build_state_prompt_for_agent(agent, state)
    augment_context_with_environment(
        current_context,
        state_prompt=state_prompt,
        recent_info=recent_info,
    )
    current_keywords = build_current_keywords(current_context, recent_info)
    supply = current_context.get("counter_supply") or {}
    if supply.get("no_onion_on_counter"):
        current_keywords.append("no_onion_on_counter")
    if supply.get("no_dish_on_counter"):
        current_keywords.append("no_dish_on_counter")
    sp = current_context.get("supply_phase")
    if sp and sp != "unknown":
        current_keywords.append(str(sp))
    log["current_context"] = {k: v for k, v in current_context.items() if not k.startswith("_")}
    log["current_keywords"] = current_keywords
    log["supply_phase"] = sp

    retrieval_reason = "injected"
    if mode == "random_node":
        layout_filter = current_context.get("layout")
        pool = [
            n
            for n in skill_nodes
            if not layout_filter
            or (n.get("context") or {}).get("layout") == layout_filter
        ]
        if not pool:
            log["reason"] = "layout_mismatch"
            return "", log
        node = random.choice(pool)
        score = 0.0
        retrieval_reason = "random_node_ablation"
    else:
        hits, retrieval_reason = retrieve_skill_node(
            current_context,
            current_keywords,
            skill_nodes,
            top_k=top_k,
            threshold=threshold,
            fallback_best_below_threshold=False,
            recent_info=recent_info,
            trigger_first=True,
        )
        if not hits:
            log["reason"] = retrieval_reason
            return "", log
        node, score = hits[0]
        log["trigger_tag"] = retrieval_reason if retrieval_reason.startswith("trigger_") else None
        log["best_candidate_score"] = round(float(score), 4)

    inject_mode = "content_only" if mode == "content_only" else "content_code_hint"
    if mode == "random_node":
        inject_mode = "content_code_hint"

    text = format_skill_memory_for_prompt(node, score=score, mode=inject_mode)
    log["retrieved_node_id"] = node.get("node_id")
    log["retrieval_score"] = round(float(score), 4)
    log["injected"] = True
    log["injected_text"] = text
    log["reason"] = retrieval_reason
    return "\n\n" + text, log
