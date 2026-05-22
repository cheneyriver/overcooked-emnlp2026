"""Build entropy / skill-injected planner trace rows from episode logs."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _skill_summary(skill_retrieval: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    sr = skill_retrieval or {}
    nodes = []
    for key in ("selected_nodes", "seed_nodes", "expanded_nodes", "reranked_nodes"):
        for n in sr.get(key) or []:
            if isinstance(n, dict) and n.get("node_id"):
                nodes.append(
                    {
                        "node_id": n.get("node_id"),
                        "final_score": n.get("final_score", n.get("score")),
                        "role": n.get("role"),
                        "relation_type": n.get("relation_type"),
                    }
                )
    text = sr.get("injected_text") or ""
    if isinstance(text, str) and len(text) > 800:
        text = text[:800] + "...[truncated]"
    return {
        "enabled": sr.get("enabled"),
        "injected": bool(sr.get("injected")),
        "reason": sr.get("reason"),
        "graph_aware": sr.get("graph_aware"),
        "retrieved_node_id": sr.get("retrieved_node_id"),
        "retrieval_score": sr.get("retrieval_score"),
        "selected_nodes": nodes[:12],
        "used_edges_count": len(sr.get("used_edges") or []),
        "current_context": sr.get("current_context"),
        "injected_text_preview": text or None,
    }


def row_from_llm_io_entry(
    entry: Dict[str, Any],
    *,
    episode_id: Optional[int] = None,
    player_id: Optional[int] = None,
    player_key: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Normalize one planner row from episode_llm_log or episode_*_llm_io.jsonl."""
    if (entry.get("module") or "") != "planner":
        return None
    inp = entry.get("input") or {}
    out = entry.get("output") or {}
    sr = inp.get("skill_retrieval") or entry.get("skill_retrieval") or {}
    ec = entry.get("entropy_comm") or {}
    dbg = ec.get("debug") or {}
    prompt = inp.get("lite_prompt") or inp.get("prompt") or ""
    skill = _skill_summary(sr)
    entropy = ec.get("entropy") or {}
    row = {
        "episode_id": episode_id if episode_id is not None else entry.get("episode_id"),
        "timestep": entry.get("timestep"),
        "player_id": player_id if player_id is not None else entry.get("player_id"),
        "player_key": player_key or entry.get("player_key"),
        "lite_scoring": entry.get("lite_scoring"),
        "skill": skill,
        "entropy_comm": {
            "enabled": ec.get("enabled"),
            "entropy": entropy,
            "outgoing_message": ec.get("outgoing_message"),
            "partner_message": ec.get("partner_message"),
            "partner_adoption": ec.get("partner_adoption"),
            "debug": ec.get("debug"),
            "error": ec.get("error"),
        },
        "comm_mode": entropy.get("mode"),
        "h_skill": entropy.get("h_skill"),
        "h_graph": entropy.get("h_graph"),
        "h_coop": entropy.get("h_coop"),
        "h_comm": entropy.get("h_comm"),
        "has_comm_block_in_prompt": "Adaptive communication context" in prompt,
        "partner_plan_action": (inp.get("partner_plan") or {}).get("final_action"),
        "original_mode": (ec.get("original_mode") or dbg.get("original_mode")),
        "final_mode": (ec.get("final_mode") or dbg.get("final_mode") or entropy.get("mode")),
        "mode_policy_reason": (ec.get("mode_policy_reason") or dbg.get("mode_policy_reason")),
        "cold_start_override": ec.get("cold_start_override", dbg.get("cold_start_override")),
        "critical_conflict": ec.get("critical_conflict", dbg.get("critical_conflict")),
        "critical_rules": ec.get("critical_rules") or dbg.get("critical_rules") or [],
        "layout_message_template": ec.get("layout_message_template")
        or dbg.get("layout_message_template"),
        "skill_identifiers_used": ec.get("skill_identifiers_used")
        or dbg.get("skill_identifiers_used")
        or [],
        "adoption_method": (ec.get("partner_adoption") or {}).get("method")
        or dbg.get("adoption_method"),
        "delta_h": (ec.get("partner_adoption") or {}).get("delta_h") or dbg.get("delta_h"),
        "adoption_effects": (ec.get("partner_adoption") or {}).get("effects")
        or dbg.get("adoption_effects")
        or [],
        "outgoing_message_pre_planner": ec.get("outgoing_message_pre_planner")
        or dbg.get("outgoing_message_pre_planner"),
        "outgoing_message_board": ec.get("outgoing_message_board")
        or dbg.get("outgoing_message_board"),
        "message_preserved_after_planner": ec.get("message_preserved_after_planner", dbg.get("message_preserved_after_planner")),
        "selected_mla_attached": ec.get("selected_mla_attached") or dbg.get("selected_mla_attached"),
        "comm_intent": ec.get("intent") or dbg.get("intent"),
        "coordination_contract": ec.get("coordination_contract")
        or (ec.get("partner_adoption") or {}).get("coordination_contract"),
        "planner_output": {
            "proposed_ml_action": out.get("proposed_ml_action"),
            "final_ml_action": out.get("final_ml_action") or entry.get("final_ml_action"),
            "correction_reason": out.get("correction_reason") or entry.get("correction_reason"),
        },
    }
    return row


def iter_llm_io_jsonl(path: str) -> Iterable[Dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def build_rows_from_llm_io_path(path: str) -> List[Dict[str, Any]]:
    rows = []
    for entry in iter_llm_io_jsonl(path):
        row = row_from_llm_io_entry(entry)
        if row:
            rows.append(row)
    rows.sort(key=lambda r: (r.get("timestep") or 0, r.get("player_id") or 0))
    return rows


def build_rows_from_summary_proagent_logs(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows = []
    ep = (summary.get("episode_id") if summary.get("episode_id") is not None else
          (summary.get("metadata") or {}).get("episode_id"))
    for player_key, log in (summary.get("proagent_logs") or {}).items():
        if not log.get("is_proagent"):
            continue
        pid = log.get("player_id")
        for entry in log.get("episode_llm_log") or []:
            row = row_from_llm_io_entry(
                entry, episode_id=ep, player_id=pid, player_key=player_key
            )
            if row:
                rows.append(row)
    rows.sort(key=lambda r: (r.get("timestep") or 0, r.get("player_id") or 0))
    return rows


def filter_skill_injected_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [r for r in rows if (r.get("skill") or {}).get("injected")]


def summarize_entropy_trace(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    modes = Counter(r.get("comm_mode") or "unknown" for r in rows if
                    (r.get("entropy_comm") or {}).get("enabled"))
    skill_inj = sum(1 for r in rows if (r.get("skill") or {}).get("injected"))
    enabled = sum(1 for r in rows if (r.get("entropy_comm") or {}).get("enabled"))
    transitions = []
    prev_by_player: Dict[int, str] = {}
    for r in rows:
        if not (r.get("entropy_comm") or {}).get("enabled"):
            continue
        pid = r.get("player_id")
        mode = r.get("comm_mode")
        if pid is None or not mode:
            continue
        prev = prev_by_player.get(pid)
        if prev and prev != mode:
            transitions.append({
                "timestep": r.get("timestep"),
                "player_id": pid,
                "from_mode": prev,
                "to_mode": mode,
                "h_comm": r.get("h_comm"),
            })
        prev_by_player[pid] = mode
    h_comms = [r.get("h_comm") for r in rows if r.get("h_comm") is not None]
    return {
        "planner_calls": len(rows),
        "entropy_comm_enabled_calls": enabled,
        "skill_injected_calls": skill_inj,
        "comm_mode_counts": dict(modes),
        "comm_mode_transitions": transitions,
        "h_comm": {
            "min": min(h_comms) if h_comms else None,
            "max": max(h_comms) if h_comms else None,
            "avg": (sum(h_comms) / len(h_comms)) if h_comms else None,
        },
    }


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    import os
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
