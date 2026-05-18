"""Build prerequisite / improves / co_occurs_with edges between skill nodes."""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

from .schemas import CONTEXT_KEYS, MIDDLE_LEVEL_SKILLS
from .skill_graph_store import load_skill_graph, save_skill_graph

_SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_OPENAI_KEY_FILE = os.path.join(_SRC_DIR, "openai_key.txt")
_OPENAI_BASE_FILE = os.path.join(_SRC_DIR, "openai_api_base.txt")

DEFAULT_API_SLEEP = float(os.environ.get("API_SLEEP_SECONDS", "1.0"))
DEFAULT_API_ERROR_SLEEP = float(os.environ.get("API_ERROR_SLEEP_SECONDS", "5.0"))

ALLOWED_EDGE_TYPES = frozenset({"prerequisite", "improves", "co_occurs_with"})
EDGE_JUDGE_SYSTEM_PROMPT = """You are building a Skill Graph for an Overcooked multi-agent planning system.
Each skill node is a reusable case-based skill memory with:
- context: when the skill is applicable
- content: high-level skill description
- code_hint: middle-level action sequence for the Planner

Your task is to decide whether two skill nodes have a meaningful relation.

Allowed edge types:

1. prerequisite:
Node A should be applied before Node B, because A prepares, enables, checks, recovers, synchronizes, or assigns conditions required for B to work.

2. improves:
Node A provides a better response to the problem, failure, stagnation, or inefficiency described by Node B.

3. co_occurs_with:
Node A and Node B often support the same successful behavior or frequently appear together as complementary experiences. There is no clear prerequisite or improvement relation.

4. none:
There is no meaningful relation.

Rules:
- Prefer prerequisite only when A clearly enables B or prevents B from failing.
- Prefer improves only when A clearly addresses a problem, failure, stuck state, or low-efficiency behavior in B.
- Prefer co_occurs_with when both skills are complementary but neither clearly comes before nor improves the other.
- If uncertain, output none or low confidence.
- Do not invent details not supported by the nodes.
- Output only valid JSON.
"""

PREREQ_A_MARKERS = (
    "recover",
    "wrong_object",
    "precondition_failure",
    "place_obj_on_counter",
    "role_switch",
)
PREREQ_B_MARKERS = ("pipeline", "delivery", "next_pot", "soup_cycle")
IMPROVES_A_MARKERS = ("restart_soup_cycle", "recover", "place_obj_on_counter")
IMPROVES_B_MARKERS = (
    "long_no_progress",
    "stuck",
    "repeated_precondition_failure",
    "low_progress",
)


def _load_openai_client() -> OpenAI:
    with open(_OPENAI_KEY_FILE, "r", encoding="utf-8") as f:
        api_key = f.read().strip()
    if not api_key:
        raise ValueError(f"Empty API key in {_OPENAI_KEY_FILE}")
    base_url = None
    if os.path.isfile(_OPENAI_BASE_FILE):
        with open(_OPENAI_BASE_FILE, "r", encoding="utf-8") as f:
            base_url = f.read().strip() or None
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url)
    return OpenAI(api_key=api_key)


def _normalize_token(s: str) -> str:
    return re.sub(r"\s+", "_", (s or "").strip().lower())


def _keyword_set(keywords: List[str]) -> Set[str]:
    return {_normalize_token(k) for k in (keywords or []) if _normalize_token(k)}


def _jaccard(a: Set[str], b: Set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _extract_middle_level_skills(code_hint: List[str]) -> Set[str]:
    blob = " ".join(code_hint or []).lower().replace("-", "_")
    found: Set[str] = set()
    for skill in MIDDLE_LEVEL_SKILLS:
        if skill in blob:
            found.add(skill)
    return found


def _node_text_blob(node: Dict[str, Any]) -> str:
    parts = [
        node.get("node_id") or "",
        node.get("content") or "",
        " ".join(node.get("keywords") or []),
        " ".join(node.get("code_hint") or []),
    ]
    ctx = node.get("context") or {}
    parts.extend(str(v) for v in ctx.values())
    return _normalize_token(" ".join(parts))


def _context_overlap_keys(ctx_a: Dict[str, Any], ctx_b: Dict[str, Any]) -> List[str]:
    overlap: List[str] = []
    for key in CONTEXT_KEYS:
        va = ctx_a.get(key)
        vb = ctx_b.get(key)
        if va is None or vb is None:
            continue
        if str(va).lower() == "unknown" or str(vb).lower() == "unknown":
            continue
        if va == vb:
            overlap.append(key)
    return overlap


def compute_pair_evidence(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
) -> Dict[str, Any]:
    ka = _keyword_set(node_a.get("keywords") or [])
    kb = _keyword_set(node_b.get("keywords") or [])
    shared_keywords = sorted(ka & kb)
    ha = _extract_middle_level_skills(node_a.get("code_hint") or [])
    hb = _extract_middle_level_skills(node_b.get("code_hint") or [])
    code_hint_overlap = sorted(ha & hb)
    context_overlap = _context_overlap_keys(
        node_a.get("context") or {},
        node_b.get("context") or {},
    )
    return {
        "shared_keywords": shared_keywords,
        "context_overlap": context_overlap,
        "code_hint_overlap": code_hint_overlap,
    }


def _agent_pair_compatible(ctx_a: Dict[str, Any], ctx_b: Dict[str, Any]) -> bool:
    pa = ctx_a.get("agent_pair")
    pb = ctx_b.get("agent_pair")
    if not pa or not pb:
        return True
    if str(pa).lower() == "unknown" or str(pb).lower() == "unknown":
        return True
    return pa == pb


def _phase_related(ctx_a: Dict[str, Any], ctx_b: Dict[str, Any]) -> bool:
    pa = str(ctx_a.get("team_phase") or "unknown").lower()
    pb = str(ctx_b.get("team_phase") or "unknown").lower()
    if pa == pb:
        return True
    if "unknown" in (pa, pb):
        return True
    related_groups = [
        {"dish_delivery", "delivery_to_next_cycle", "post_delivery_restart"},
        {"low_progress_or_stagnation", "role_switch_or_replanning"},
        {"onion_collection", "pot_cooking", "awaiting_counter_supply"},
    ]
    for group in related_groups:
        if pa in group and pb in group:
            return True
    return False


def _pair_overlap_score(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
    evidence: Dict[str, Any],
) -> float:
    ka = _keyword_set(node_a.get("keywords") or [])
    kb = _keyword_set(node_b.get("keywords") or [])
    score = _jaccard(ka, kb) * 3.0
    score += len(evidence.get("shared_keywords") or [])
    score += len(evidence.get("code_hint_overlap") or []) * 1.5
    score += len(evidence.get("context_overlap") or []) * 0.75
    return score


def is_candidate_pair(node_a: Dict[str, Any], node_b: Dict[str, Any]) -> bool:
    if node_a.get("node_id") == node_b.get("node_id"):
        return False
    ctx_a = node_a.get("context") or {}
    ctx_b = node_b.get("context") or {}
    layout_a = ctx_a.get("layout")
    layout_b = ctx_b.get("layout")
    if not layout_a or not layout_b or layout_a != layout_b:
        return False
    if not _agent_pair_compatible(ctx_a, ctx_b):
        return False

    evidence = compute_pair_evidence(node_a, node_b)
    kw_j = _jaccard(
        _keyword_set(node_a.get("keywords") or []),
        _keyword_set(node_b.get("keywords") or []),
    )
    shared_kw = len(evidence.get("shared_keywords") or [])
    hint_overlap = len(evidence.get("code_hint_overlap") or [])
    ctx_overlap = len(evidence.get("context_overlap") or [])

    context_ok = ctx_overlap >= 2 or (
        ctx_overlap >= 1 and _phase_related(ctx_a, ctx_b)
    )
    keyword_ok = kw_j >= 0.2 or shared_kw >= 2
    hint_ok = hint_overlap >= 1

    return context_ok or keyword_ok or hint_ok


def generate_candidate_pairs(
    nodes: List[Dict[str, Any]],
    *,
    max_candidate_pairs: Optional[int] = None,
) -> List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float]]:
    """Return (node_a, node_b, evidence, overlap_score) for unordered pairs."""
    candidates: List[Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], float]] = []
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            a, b = nodes[i], nodes[j]
            if not is_candidate_pair(a, b):
                continue
            evidence = compute_pair_evidence(a, b)
            score = _pair_overlap_score(a, b, evidence)
            candidates.append((a, b, evidence, score))
    candidates.sort(key=lambda x: x[3], reverse=True)
    if max_candidate_pairs is not None and max_candidate_pairs > 0:
        candidates = candidates[:max_candidate_pairs]
    return candidates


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


def _node_payload(node: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "node_id": node.get("node_id"),
        "context": node.get("context") or {},
        "keywords": node.get("keywords") or [],
        "content": node.get("content") or "",
        "code_hint": node.get("code_hint") or [],
    }


def judge_edge_with_llm(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
    *,
    model: str = "gpt-3.5-turbo",
    api_sleep: float = DEFAULT_API_SLEEP,
    api_error_sleep: float = DEFAULT_API_ERROR_SLEEP,
    max_retries: int = 3,
) -> Dict[str, Any]:
    """LLM judges the best directed edge between two nodes (or none)."""
    user_prompt = (
        "Node A:\n"
        f"{json.dumps(_node_payload(node_a), ensure_ascii=False, indent=2)}\n\n"
        "Node B:\n"
        f"{json.dumps(_node_payload(node_b), ensure_ascii=False, indent=2)}\n\n"
        "Decide the best edge relation from A to B.\n"
        "Also consider whether the reverse direction would make more sense. "
        "If the reverse direction is better, output source=node_b_id and target=node_a_id.\n\n"
        "Required output:\n"
        "{\n"
        '  "source": string,\n'
        '  "target": string,\n'
        '  "edge_type": "prerequisite" | "improves" | "co_occurs_with" | "none",\n'
        '  "confidence": number,\n'
        '  "rationale": string\n'
        "}"
    )
    client = _load_openai_client()
    messages = [
        {"role": "system", "content": EDGE_JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    last_err: Optional[Exception] = None
    for _ in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=512,
            )
            if api_sleep > 0:
                time.sleep(api_sleep)
            raw = (resp.choices[0].message.content or "").strip()
            parsed = _parse_json_object(raw)
            parsed.setdefault("source", node_a.get("node_id"))
            parsed.setdefault("target", node_b.get("node_id"))
            parsed.setdefault("edge_type", "none")
            parsed.setdefault("confidence", 0.0)
            parsed.setdefault("rationale", "")
            return parsed
        except Exception as e:
            last_err = e
            wait = max(api_error_sleep, 10.0) if "429" in str(e) else api_error_sleep
            time.sleep(wait)
    raise RuntimeError(f"LLM edge judgment failed: {last_err}")


def _blob_contains_any(blob: str, markers: Tuple[str, ...]) -> bool:
    return any(m in blob for m in markers)


def judge_edge_with_rules(
    node_a: Dict[str, Any],
    node_b: Dict[str, Any],
) -> Dict[str, Any]:
    """Rule-based fallback for directed edge A -> B."""

    def _check_prerequisite(src: Dict[str, Any], tgt: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        blob_a = _node_text_blob(src)
        blob_b = _node_text_blob(tgt)
        if _blob_contains_any(blob_a, PREREQ_A_MARKERS) and _blob_contains_any(
            blob_b, PREREQ_B_MARKERS
        ):
            return {
                "source": src.get("node_id"),
                "target": tgt.get("node_id"),
                "edge_type": "prerequisite",
                "confidence": 0.65,
                "rationale": (
                    f"{src.get('node_id')} recovers or clears preconditions needed before "
                    f"{tgt.get('node_id')} pipeline or delivery steps."
                ),
            }
        return None

    def _check_improves(src: Dict[str, Any], tgt: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        kw_a = _keyword_set(src.get("keywords") or [])
        blob_b = _node_text_blob(tgt)
        ctx_b = tgt.get("context") or {}
        progress = _normalize_token(str(ctx_b.get("progress_status") or ""))
        a_ok = any(m in kw_a or m in _node_text_blob(src) for m in IMPROVES_A_MARKERS)
        b_ok = _blob_contains_any(blob_b, IMPROVES_B_MARKERS) or any(
            m in progress for m in IMPROVES_B_MARKERS
        )
        if a_ok and b_ok:
            return {
                "source": src.get("node_id"),
                "target": tgt.get("node_id"),
                "edge_type": "improves",
                "confidence": 0.65,
                "rationale": (
                    f"{src.get('node_id')} addresses stagnation or failure patterns "
                    f"described by {tgt.get('node_id')}."
                ),
            }
        return None

    for src, tgt in ((node_a, node_b), (node_b, node_a)):
        edge = _check_prerequisite(src, tgt)
        if edge:
            return edge
        edge = _check_improves(src, tgt)
        if edge:
            return edge

    evidence = compute_pair_evidence(node_a, node_b)
    ctx_a = node_a.get("context") or {}
    ctx_b = node_b.get("context") or {}
    if (
        ctx_a.get("layout") == ctx_b.get("layout")
        and _agent_pair_compatible(ctx_a, ctx_b)
        and len(evidence.get("shared_keywords") or []) >= 3
        and len(evidence.get("code_hint_overlap") or []) >= 2
    ):
        na, nb = node_a.get("node_id"), node_b.get("node_id")
        source, target = (na, nb) if na <= nb else (nb, na)
        return {
            "source": source,
            "target": target,
            "edge_type": "co_occurs_with",
            "confidence": 0.6,
            "rationale": (
                "Both skills share layout, agent pair, and overlapping action hints "
                "as complementary case memories."
            ),
        }

    return {
        "source": node_a.get("node_id"),
        "target": node_b.get("node_id"),
        "edge_type": "none",
        "confidence": 0.0,
        "rationale": "",
    }


def make_edge_id(source: str, edge_type: str, target: str) -> str:
    return f"edge__{source}__{edge_type}__{target}"


def canonicalize_edge(edge: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(edge)
    if out.get("edge_type") == "co_occurs_with":
        s, t = out.get("source"), out.get("target")
        if s and t and s > t:
            out["source"], out["target"] = t, s
            out["edge_id"] = make_edge_id(out["source"], out["edge_type"], out["target"])
    return out


def _edge_merge_key(edge: Dict[str, Any]) -> Tuple[str, str, str]:
    e = canonicalize_edge(edge)
    return (e.get("source") or "", e.get("target") or "", e.get("edge_type") or "")


def _merge_evidence(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key in ("shared_keywords", "context_overlap", "code_hint_overlap"):
        merged = sorted(set((a.get(key) or []) + (b.get(key) or [])))
        out[key] = merged
    return out


def deduplicate_edges(edges: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge edges with same source, target, edge_type."""
    merged: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for edge in edges:
        e = canonicalize_edge(edge)
        et = e.get("edge_type")
        if et not in ALLOWED_EDGE_TYPES:
            continue
        key = _edge_merge_key(e)
        if key not in merged:
            merged[key] = e
            continue
        prev = merged[key]
        prev_stats = prev.get("stats") or {}
        new_stats = e.get("stats") or {}
        support = int(prev_stats.get("support_count", 1)) + int(
            new_stats.get("support_count", 1)
        )
        prev_conf = float(prev.get("confidence", 0))
        new_conf = float(e.get("confidence", 0))
        if new_conf > prev_conf:
            rationale = e.get("rationale") or prev.get("rationale")
        else:
            rationale = prev.get("rationale") or e.get("rationale")
        confidence = max(prev_conf, new_conf)
        merged[key] = {
            **prev,
            "edge_id": make_edge_id(key[0], key[2], key[1]),
            "confidence": confidence,
            "rationale": rationale,
            "evidence": _merge_evidence(prev.get("evidence") or {}, e.get("evidence") or {}),
            "stats": {"support_count": support},
        }
    return list(merged.values())


def build_edge_record(
    judgment: Dict[str, Any],
    evidence: Dict[str, Any],
    *,
    support_count: int = 1,
) -> Optional[Dict[str, Any]]:
    edge_type = judgment.get("edge_type")
    if edge_type not in ALLOWED_EDGE_TYPES:
        return None
    source = judgment.get("source")
    target = judgment.get("target")
    if not source or not target or source == target:
        return None
    confidence = float(judgment.get("confidence", 0))
    edge = {
        "edge_id": make_edge_id(source, edge_type, target),
        "source": source,
        "target": target,
        "edge_type": edge_type,
        "confidence": min(1.0, max(0.0, confidence)),
        "rationale": (judgment.get("rationale") or "").strip(),
        "evidence": {
            "shared_keywords": list(evidence.get("shared_keywords") or []),
            "context_overlap": list(evidence.get("context_overlap") or []),
            "code_hint_overlap": list(evidence.get("code_hint_overlap") or []),
        },
        "stats": {"support_count": support_count},
    }
    return canonicalize_edge(edge)


def validate_edges_against_nodes(
    edges: List[Dict[str, Any]],
    node_ids: Set[str],
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for edge in edges:
        s, t = edge.get("source"), edge.get("target")
        if s not in node_ids or t not in node_ids:
            continue
        if edge.get("edge_type") not in ALLOWED_EDGE_TYPES:
            continue
        out.append(canonicalize_edge(edge))
    return out


def merge_edge_lists(
    existing_edges: List[Dict[str, Any]],
    new_edges: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    return deduplicate_edges(list(existing_edges or []) + list(new_edges or []))


def build_skill_edges(
    skill_graph_path: str,
    output_path: Optional[str] = None,
    *,
    use_llm: bool = True,
    confidence_threshold: float = 0.6,
    max_candidate_pairs: Optional[int] = None,
    gpt_model: str = "gpt-3.5-turbo",
    api_sleep: float = DEFAULT_API_SLEEP,
    api_error_sleep: float = DEFAULT_API_ERROR_SLEEP,
) -> Dict[str, Any]:
    """
    Read skill_graph.json, build edges for candidate node pairs, merge, and save.

    Returns a summary dict for CLI / logging.
    """
    graph = load_skill_graph(skill_graph_path)
    nodes = list(graph.get("nodes") or [])
    node_ids = {n.get("node_id") for n in nodes if n.get("node_id")}
    existing_edges = validate_edges_against_nodes(
        list(graph.get("edges") or []),
        node_ids,
    )

    candidates = generate_candidate_pairs(
        nodes,
        max_candidate_pairs=max_candidate_pairs,
    )

    created_edges: List[Dict[str, Any]] = []
    edge_type_counts = {"prerequisite": 0, "improves": 0, "co_occurs_with": 0}
    llm_failures = 0

    for node_a, node_b, evidence, _score in candidates:
        judgment: Dict[str, Any]
        if use_llm:
            try:
                judgment = judge_edge_with_llm(
                    node_a,
                    node_b,
                    model=gpt_model,
                    api_sleep=api_sleep,
                    api_error_sleep=api_error_sleep,
                )
            except Exception:
                llm_failures += 1
                judgment = judge_edge_with_rules(node_a, node_b)
        else:
            judgment = judge_edge_with_rules(node_a, node_b)

        if judgment.get("edge_type") == "none":
            continue
        if float(judgment.get("confidence", 0)) < confidence_threshold:
            continue

        src = judgment.get("source")
        tgt = judgment.get("target")
        if src not in node_ids or tgt not in node_ids:
            continue

        edge = build_edge_record(judgment, evidence)
        if not edge:
            continue
        created_edges.append(edge)
        et = edge.get("edge_type")
        if et in edge_type_counts:
            edge_type_counts[et] += 1

    merged_edges = merge_edge_lists(existing_edges, created_edges)
    merged_edges = validate_edges_against_nodes(merged_edges, node_ids)

    graph["edges"] = merged_edges
    dest = output_path or skill_graph_path
    save_skill_graph(dest, graph)

    return {
        "skill_graph_path": skill_graph_path,
        "output_path": dest,
        "num_nodes": len(nodes),
        "num_candidate_pairs": len(candidates),
        "num_edges_created": len(created_edges),
        "num_edges_saved": len(merged_edges),
        "edge_type_counts": edge_type_counts,
        "llm_failures": llm_failures,
        "use_llm": use_llm,
        "confidence_threshold": confidence_threshold,
    }
