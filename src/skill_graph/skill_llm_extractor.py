"""LLM-based skill node extraction from rule-prepared episode segments."""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

from .schemas import CONTEXT_KEYS, MIDDLE_LEVEL_SKILLS, empty_stats
from .schemas import ALLOWED_MEMORY_TYPES
from .skill_extractor import (
    MAX_NODES_PER_EPISODE,
    MIN_NODES_PER_EPISODE,
    generate_skill_nodes_from_segments,
    prepare_skill_node_for_validation,
    validate_and_normalize_nodes,
)

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPENAI_KEY_FILE = os.path.join(_SRC_DIR, "openai_key.txt")
_OPENAI_BASE_FILE = os.path.join(_SRC_DIR, "openai_api_base.txt")

DEFAULT_API_SLEEP = float(os.environ.get("API_SLEEP_SECONDS", "1.0"))
DEFAULT_API_ERROR_SLEEP = float(os.environ.get("API_ERROR_SLEEP_SECONDS", "5.0"))

ALLOWED_TEAM_PHASES = (
    "onion_collection",
    "pot_cooking",
    "dish_delivery",
    "delivery_to_next_cycle",
    "post_delivery_restart",
    "role_switch_or_replanning",
    "awaiting_counter_supply",
    "parallel_subtask_execution",
    "low_progress_or_stagnation",
    "unknown",
)
ALLOWED_POT_STATUS = (
    "empty",
    "has_1_onion",
    "has_2_onions",
    "full",
    "cooking",
    "ready",
    "ready_or_just_emptied",
    "cooking_or_full",
    "needs_onions_or_empty",
    "empty_or_reset",
    "unknown",
)
ALLOWED_SELF_STATUS = (
    "holding_nothing",
    "holding_onion",
    "holding_dish",
    "holding_soup",
    "holding_wrong_object",
    "holding_onion_or_empty",
    "idle_or_unclear",
    "unknown",
)
ALLOWED_PROGRESS = (
    "normal_progress",
    "reward_or_delivery_nearby",
    "long_no_progress",
    "long_no_progress_after_delivery",
    "low_progress_with_repeated_precondition_failure",
    "unknown",
)

SYSTEM_PROMPT = """You are a skill-memory extractor for the Overcooked ProAgent team.

You receive structured summaries of ONE completed episode (candidate segments from logs).
Your job is to distill 4-8 diverse reusable memory nodes for future Planner retrieval.

Each node is a case-based memory, NOT executable code.

You must extract diverse memory types, not only scoring skills.
Prefer a balanced set when evidence supports it:
- scoring_skill: actions that directly lead to reward, such as delivery or pot loading.
- coordination_skill: complementary role behavior between two agents.
- waiting_skill: useful waiting behavior, such as holding a dish while soup is cooking without blocking the pot.
- transition_skill: what to do after a phase changes, such as delivery -> refill.
- failure_avoidance_skill: how to avoid repeated mistakes, blocking, duplicated roles, or wrong-object actions.
- recovery_skill: how to recover from stagnation, low progress, or repeated failed preconditions.

Rules:
- Output ONLY valid JSON (no markdown fences) as an object: {"skill_nodes": [ ... ]}
- Target 4-8 nodes per episode when segments provide enough evidence; use fewer only if the episode is extremely short or nearly empty.
- Each node MUST include memory_type (one of the six types above).
- content: when this skill applies and what to do (plain English, specific, actionable).
- code_hint: MUST be a JSON array of strings (never a single string), 1-5 lines, e.g.
  ["wait(1)"] or ["pickup_onion", "put_onion_in_pot"]. Use ONLY these middle-level actions:
  pickup_onion, pickup_dish, put_onion_in_pot, fill_dish_with_soup, deliver_soup,
  place_obj_on_counter, wait (write as wait(1)). Never use "N/A".
- For forced_coordination layout:
  * Player 0 can ONLY pickup from shared middle counters (not all X tiles on the map).
  * If counters lack onions/dishes, skills for P0 must prioritize wait(1) — never
    pickup_onion when NO onion on counter.
  * Player 1 supplier loop: pickup_onion -> place_obj_on_counter while pots need onions.
  * Player 1: when any pot is cooking/ready and counter has NO dish -> pickup_dish from
    dispenser -> place_obj_on_counter (do not wait).
  * Player 0: if holding onion but pot is cooking/ready soon -> place_obj_on_counter first,
    then pickup_dish for fill/deliver.
  * Never recommend more than two dishes on the shared counter at once.
- Ground each node in specific segment evidence (reward, failure, stagnation, coordination, relay).
- Do NOT copy generic soup-cycle lists without scene conditions.
- When a segment pattern is counter_relay_before_delivery, counter_relay_handoff, or the summary
  mentions place_obj_on_counter with pickup_onion/pickup_dish before deliver_soup (especially on
  counter_circuit), you MUST include at least one coordination_skill node describing shared-counter
  relay: stage with place_obj_on_counter, partner picks up from counter, then pot/delivery — NOT
  "avoid counter placements" or "without extra counter placements" when evidence shows relay helped.
- code_hint for relay skills: use place_obj_on_counter together with pickup_onion or pickup_dish
  (state-conditioned); never start a chain with pickup_dish when the node context is holding_dish.
- Avoid near-duplicate nodes: different memory_type or clearly different situation/action focus.
- node_id: snake_case, prefix with layout short name (e.g. cramped_wait_with_dish_while_cooking).
- context must include layout, agent_pair, team_phase, pot_status, self_status,
  teammate_status, progress_status (use allowed enum values when possible).
- keywords: 10-18 short tokens for retrieval (layout, agent_pair, phase, memory_type, failed skills).
- stats: support_count (1), utility (0.0-1.0), confidence (0.0-1.0) — your confidence
  that this skill helps future episodes.

Forbidden in nodes: evidence arrays, triggers, communication fields, prefer/avoid lists.
"""


def _load_openai_client() -> Tuple[OpenAI, Optional[str]]:
    with open(_OPENAI_KEY_FILE, "r", encoding="utf-8") as f:
        api_key = f.read().strip()
    if not api_key:
        raise ValueError(f"Empty API key in {_OPENAI_KEY_FILE}")
    base_url = None
    if os.path.isfile(_OPENAI_BASE_FILE):
        with open(_OPENAI_BASE_FILE, "r", encoding="utf-8") as f:
            base_url = f.read().strip() or None
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url), base_url
    return OpenAI(api_key=api_key), None


def _layout_prefix(layout: Optional[str]) -> str:
    if not layout:
        return "unknown"
    return layout.split("_")[0] if "_" in layout else layout


def build_episode_digest_for_llm(
    episode_meta: Dict[str, Any],
    compact_segments: List[Dict[str, Any]],
    *,
    max_segments: int = 12,
) -> str:
    """Rule-prepared text bundle for the LLM (no skill content here)."""
    lines = [
        "# Episode metadata",
        json.dumps(episode_meta, ensure_ascii=False, indent=2),
        "",
        f"# Candidate segments ({len(compact_segments)} total, showing up to {max_segments})",
    ]
    for seg in compact_segments[:max_segments]:
        lines.append(json.dumps(seg, ensure_ascii=False))
    if len(compact_segments) > max_segments:
        lines.append(f"... ({len(compact_segments) - max_segments} more segments omitted)")
    lines.append("")
    lines.append("# Allowed context enums (use closest match)")
    lines.append(f"team_phase: {list(ALLOWED_TEAM_PHASES)}")
    lines.append(f"pot_status: {list(ALLOWED_POT_STATUS)}")
    lines.append(f"self_status: {list(ALLOWED_SELF_STATUS)}")
    lines.append(f"progress_status: {list(ALLOWED_PROGRESS)}")
    lines.append("")
    lines.append("# Allowed memory_type values (required on every node)")
    lines.append(f"memory_type: {sorted(ALLOWED_MEMORY_TYPES)}")
    return "\n".join(lines)


def _parse_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    if not text:
        return {}
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                data = json.loads(text[start : end + 1])
                return data if isinstance(data, dict) else {}
            except json.JSONDecodeError:
                pass
    return {}


def _normalize_context(ctx: Dict[str, Any], episode_meta: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    layout = episode_meta.get("layout") or ctx.get("layout") or "unknown"
    out["layout"] = layout
    out["agent_pair"] = episode_meta.get("agent_pair") or ctx.get("agent_pair") or "unknown-unknown"
    for key in CONTEXT_KEYS:
        if key in ("layout", "agent_pair"):
            continue
        val = ctx.get(key) or "unknown"
        out[key] = str(val)
    return out


def _ensure_node_id(node: Dict[str, Any], layout: str) -> str:
    nid = (node.get("node_id") or "").strip()
    prefix = _layout_prefix(layout)
    if not nid:
        slug = re.sub(r"[^a-z0-9]+", "_", (node.get("content") or "skill")[:40].lower()).strip("_")
        nid = f"{prefix}_{slug or 'skill'}"
    if not nid.startswith(prefix + "_") and prefix != "unknown":
        nid = f"{prefix}_{nid}"
    return nid


def _call_llm_extract(
    user_prompt: str,
    *,
    model: str,
    api_sleep: float,
    api_error_sleep: float,
    max_retries: int = 3,
) -> Tuple[str, List[Dict[str, str]]]:
    client, _ = _load_openai_client()
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    last_err = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.2,
                max_tokens=4096,
            )
            if api_sleep > 0:
                time.sleep(api_sleep)
            text = (resp.choices[0].message.content or "").strip()
            return text, messages
        except Exception as e:
            last_err = e
            wait = max(api_error_sleep, 10.0) if "429" in str(e) else api_error_sleep
            time.sleep(wait)
    raise RuntimeError(f"LLM skill extraction failed after {max_retries} tries: {last_err}")


def generate_skill_nodes_with_llm(
    episode_meta: Dict[str, Any],
    compact_segments: List[Dict[str, Any]],
    *,
    model: str = "gpt-3.5-turbo",
    api_sleep: float = DEFAULT_API_SLEEP,
    api_error_sleep: float = DEFAULT_API_ERROR_SLEEP,
    max_nodes: int = MAX_NODES_PER_EPISODE,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Use LLM to produce skill nodes from rule-prepared segments.

    Returns (skill_nodes, llm_io_record).
    """
    digest = build_episode_digest_for_llm(episode_meta, compact_segments)
    user_prompt = (
        f"Extract {MIN_NODES_PER_EPISODE}-{MAX_NODES_PER_EPISODE} diverse skill memory "
        f"nodes from this episode evidence. Include multiple memory_type categories when "
        f"supported by segments (not only scoring_skill).\n\n"
        + digest
    )
    raw_text, messages = _call_llm_extract(
        user_prompt,
        model=model,
        api_sleep=api_sleep,
        api_error_sleep=api_error_sleep,
    )
    parsed = _parse_json_object(raw_text)
    raw_nodes = parsed.get("skill_nodes") or parsed.get("nodes") or []
    if isinstance(raw_nodes, dict):
        raw_nodes = [raw_nodes]

    layout = episode_meta.get("layout") or "unknown"
    normalized: List[Dict[str, Any]] = []
    for item in raw_nodes[: max_nodes * 2]:
        if not isinstance(item, dict):
            continue
        ctx = _normalize_context(item.get("context") or {}, episode_meta)
        prepared = prepare_skill_node_for_validation(
            {
                "node_id": _ensure_node_id(item, layout),
                "context": ctx,
                "keywords": item.get("keywords") or [],
                "content": (item.get("content") or "").strip(),
                "code_hint": item.get("code_hint"),
                "stats": item.get("stats") or empty_stats(),
            },
            episode_meta,
        )
        normalized.append(prepared)

    skill_nodes = validate_and_normalize_nodes(normalized)[:max_nodes]
    fallback_used = None
    if (episode_meta.get("layout") or "") == "forced_coordination":
        from skill_graph.fc_skill_seeds import merge_fc_baseline_nodes

        skill_nodes = merge_fc_baseline_nodes(skill_nodes, max_total=max_nodes)
        if len(skill_nodes) > len(normalized):
            fallback_used = fallback_used or "fc_baseline_seeds_merged"
    if not skill_nodes:
        rule_candidates = generate_skill_nodes_from_segments(
            episode_meta, compact_segments
        )
        rule_prepared = [
            prepare_skill_node_for_validation(n, episode_meta) for n in rule_candidates
        ]
        skill_nodes = validate_and_normalize_nodes(rule_prepared)[:max_nodes]
        if skill_nodes:
            fallback_used = "rule_based_after_llm_validation_empty"

    llm_record = {
        "model": model,
        "messages": messages,
        "raw_response": raw_text,
        "parsed_skill_node_count": len(skill_nodes),
        "normalization_fallback": fallback_used,
        "raw_node_count": len(raw_nodes),
    }
    return skill_nodes, llm_record
