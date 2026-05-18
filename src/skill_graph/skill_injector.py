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
    code_hints_should_be_conditional,
    retrieve_graph_skills,
    retrieve_skill_node,
)

INJECTION_MODES = frozenset({
    "none",
    "content_only",
    "content_code_hint",
    "random_node",
    "graph_context",
})

ROLE_SECTION_TITLES = {
    "current": "Current matched skill",
    "prerequisite": "Prerequisite skill",
    "recovery": "Recovery skill",
    "complementary": "Complementary skill",
}


def format_skill_memory_for_prompt(
    node: Dict[str, Any],
    score: Optional[float] = None,
    mode: str = "content_code_hint",
) -> str:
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


def _format_code_hints_block(
    node: Dict[str, Any],
    current_context: Dict[str, Any],
    *,
    include_hints: bool,
) -> List[str]:
    if not include_hints:
        return []
    hints = [str(h).strip() for h in (node.get("code_hint") or []) if str(h).strip()]
    if not hints:
        return []
    conditional = code_hints_should_be_conditional(node, current_context)
    lines = ["Code hint:"]
    prefix = "(conditional) " if conditional else ""
    for h in hints:
        lines.append(f"- {prefix}{h}")
    if conditional:
        lines.append(
            "  (Apply only if the current held object, pot status, and counter supply make this feasible.)"
        )
    return lines


def format_graph_context_for_prompt(
    selected: List[Dict[str, Any]],
    current_context: Dict[str, Any],
    *,
    include_code_hints: bool = True,
) -> str:
    if not selected:
        return ""
    lines = [
        "Relevant skill graph memory (graph-aware):",
        "The following case-based skills are related through the skill graph.",
        "",
    ]
    seen_roles: set = set()
    for entry in selected:
        role = entry.get("role") or "current"
        if role in seen_roles and role != "current":
            continue
        seen_roles.add(role)
        node = entry.get("node") or {}
        title = ROLE_SECTION_TITLES.get(role, role.replace("_", " ").title())
        lines.append(f"### {title}")
        lines.append(f"- node_id: {node.get('node_id')}")
        if entry.get("why_selected"):
            lines.append(f"- Why selected: {entry['why_selected']}")
        rel = entry.get("relation_type")
        if rel and rel != "seed":
            rel_to = "current matched skill"
            if role == "prerequisite":
                rel_to = "complete this before the current matched skill"
            elif role == "recovery":
                rel_to = "addresses failure/stagnation related to the current skill"
            elif role == "complementary":
                rel_to = "complements the current matched skill"
            conf = entry.get("confidence")
            conf_s = f", confidence={conf:.2f}" if conf is not None else ""
            lines.append(f"- Relation: {rel} ({rel_to}{conf_s})")
        content = (node.get("content") or "").strip()
        if content:
            lines.append(f"- Content: {content}")
        lines.extend(
            _format_code_hints_block(node, current_context, include_hints=include_code_hints)
        )
        lines.append("")
    lines.append(
        "Use these skills as structured guidance. Prefer prerequisite/recovery skills "
        "when they match live pot status, held object, and counter supply."
    )
    return "\n".join(lines).strip()


def _base_skill_retrieval_log(
    enabled: bool,
    mode: str,
    path_resolution: Optional[Dict[str, Any]] = None,
    loaded_count: int = 0,
) -> Dict[str, Any]:
    pr = path_resolution or {}
    return {
        "enabled": bool(enabled),
        "mode": mode,
        "graph_aware": False,
        "original_skill_node_path": pr.get("original_skill_node_path"),
        "resolved_skill_node_path": pr.get("resolved_skill_node_path"),
        "fallback_used": pr.get("fallback_used", False),
        "loaded_skill_nodes_count": int(loaded_count),
        "loaded_edges_count": 0,
        "current_context": None,
        "current_keywords": [],
        "retrieved_node_id": None,
        "retrieval_score": 0.0,
        "injected": False,
        "injected_text": None,
        "trigger_tag": None,
        "supply_phase": None,
        "seed_nodes": [],
        "expanded_nodes": [],
        "selected_nodes": [],
        "used_edges": [],
        "fallback_reason": None,
    }


def _apply_graph_log(log: Dict[str, Any], graph_result: Dict[str, Any]) -> None:
    log["graph_aware"] = bool(graph_result.get("graph_aware"))
    log["seed_nodes"] = graph_result.get("seed_nodes") or []
    log["expanded_nodes"] = graph_result.get("expanded_nodes") or []
    log["selected_nodes"] = graph_result.get("selected_nodes") or []
    log["used_edges"] = graph_result.get("used_edges") or []
    log["fallback_reason"] = graph_result.get("fallback_reason")
    log["graph_debug"] = graph_result.get("debug")
    selected = graph_result.get("selected_nodes") or []
    if selected:
        primary = next((s for s in selected if s.get("role") == "current"), selected[0])
        log["retrieved_node_id"] = primary.get("node_id")
        log["retrieval_score"] = primary.get("final_score", primary.get("base_score", 0))


def _build_context_bundle(
    agent: Any,
    state: Any,
    *,
    layout: Optional[str],
    agent_pair: Optional[str],
) -> Tuple[Dict[str, Any], Dict[str, Any], List[str], str]:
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
    return recent_info, current_context, current_keywords, state_prompt


def run_skill_retrieval_and_injection(
    agent: Any,
    state: Any,
    *,
    enabled: bool,
    skill_nodes: List[Dict[str, Any]],
    skill_graph: Optional[Dict[str, Any]] = None,
    injection_mode: str = "content_code_hint",
    top_k: int = 1,
    threshold: float = 0.5,
    layout: Optional[str] = None,
    agent_pair: Optional[str] = None,
    path_resolution: Optional[Dict[str, Any]] = None,
    loaded_skill_nodes_count: Optional[int] = None,
    use_skill_edges: bool = True,
    edge_hops: int = 1,
    max_expanded: int = 4,
    relation_weights: Optional[Dict[str, float]] = None,
) -> Tuple[str, Dict[str, Any]]:
    mode = injection_mode if injection_mode in INJECTION_MODES else "content_code_hint"
    loaded_count = (
        int(loaded_skill_nodes_count)
        if loaded_skill_nodes_count is not None
        else len(skill_nodes or [])
    )
    log = _base_skill_retrieval_log(enabled, mode, path_resolution, loaded_count)
    graph = skill_graph if skill_graph is not None else {"nodes": skill_nodes or [], "edges": []}
    log["loaded_edges_count"] = len(graph.get("edges") or [])

    if not enabled:
        log["reason"] = "disabled"
        return "", log
    if mode == "none":
        log["reason"] = "mode_none"
        return "", log
    if not skill_nodes:
        pr_reason = (path_resolution or {}).get("reason")
        log["reason"] = "skill_graph_not_found_yet" if pr_reason == "skill_graph_not_found_yet" else "no_skill_nodes_loaded"
        return "", log

    try:
        recent_info, current_context, current_keywords, _ = _build_context_bundle(
            agent, state, layout=layout, agent_pair=agent_pair
        )
    except Exception as exc:
        log["reason"] = "context_build_failed"
        log["fallback_reason"] = str(exc)
        return "", log

    log["current_context"] = {k: v for k, v in current_context.items() if not k.startswith("_")}
    log["current_keywords"] = current_keywords
    log["supply_phase"] = current_context.get("supply_phase")

    retrieval_reason = "injected"
    use_graph = bool(use_skill_edges) and len(graph.get("edges") or []) > 0

    if mode == "random_node":
        layout_filter = current_context.get("layout")
        pool = [
            n for n in skill_nodes
            if not layout_filter or (n.get("context") or {}).get("layout") == layout_filter
        ]
        if not pool:
            log["reason"] = "layout_mismatch"
            return "", log
        node = random.choice(pool)
        text = format_skill_memory_for_prompt(node, mode="content_code_hint")
        log.update({"retrieved_node_id": node.get("node_id"), "injected": True, "injected_text": text, "reason": "random_node_ablation"})
        return "\n\n" + text, log

    if use_graph:
        try:
            graph_result = retrieve_graph_skills(
                graph,
                current_context,
                current_keywords,
                recent_info=recent_info,
                top_k_seed=max(1, top_k),
                max_expanded=max_expanded,
                use_edges=True,
                edge_hops=edge_hops,
                threshold=threshold,
                trigger_first=True,
                relation_weights=relation_weights,
            )
            _apply_graph_log(log, graph_result)
            retrieval_reason = graph_result.get("reason") or "graph_injected"
            if retrieval_reason.startswith("trigger_"):
                log["trigger_tag"] = retrieval_reason
            selected_objects = graph_result.get("selected_node_objects") or []
            if not selected_objects:
                use_graph = False
                log["fallback_reason"] = graph_result.get("reason") or "no_graph_selection"
            else:
                if mode == "graph_context":
                    text = format_graph_context_for_prompt(selected_objects, current_context)
                else:
                    primary = next(
                        (c for c in selected_objects if c.get("role") == "current"),
                        selected_objects[0],
                    )
                    inject_fmt = "content_only" if mode == "content_only" else "content_code_hint"
                    text = format_skill_memory_for_prompt(
                        primary.get("node") or {}, score=primary.get("final_score"), mode=inject_fmt
                    )
                log.update({"injected": True, "injected_text": text, "reason": retrieval_reason})
                return "\n\n" + text, log
        except Exception as exc:
            use_graph = False
            log["fallback_reason"] = f"graph_retrieval_error: {exc}"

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
    log["graph_aware"] = False
    if use_skill_edges and log.get("fallback_reason") is None:
        log["fallback_reason"] = "node_only_fallback"
    inject_mode = "content_only" if mode == "content_only" else "content_code_hint"
    text = format_skill_memory_for_prompt(node, score=score, mode=inject_mode)
    log.update({
        "retrieved_node_id": node.get("node_id"),
        "retrieval_score": round(float(score), 4),
        "seed_nodes": [{"node_id": node.get("node_id"), "base_score": round(float(score), 4)}],
        "selected_nodes": [{"node_id": node.get("node_id"), "role": "current", "final_score": round(float(score), 4), "relation_type": "seed"}],
        "injected": True,
        "injected_text": text,
        "reason": retrieval_reason,
    })
    return "\n\n" + text, log
