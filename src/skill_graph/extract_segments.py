"""Extract compressed candidate segments from episode logs."""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from .schemas import MIDDLE_LEVEL_SKILLS, make_candidate_segment

PRIMITIVE_SKILLS = MIDDLE_LEVEL_SKILLS  # legacy alias for segment helpers

REWARD_WINDOW_BEFORE = 20
REWARD_WINDOW_AFTER = 5
STAGNATION_NO_COMPLETE_STEPS = 10
STAGNATION_SAME_ML_STEPS = 15
STAGNATION_WAIT_REPEAT = 5

COMPLEMENTARY_PAIRS = [
    ({"put_onion_in_pot"}, {"pickup_dish"}),
    ({"put_onion_in_pot"}, {"fill_dish_with_soup"}),
    ({"put_onion_in_pot"}, {"deliver_soup"}),
    ({"pickup_onion"}, {"pickup_dish"}),
    ({"deliver_soup"}, {"put_onion_in_pot"}),
    ({"deliver_soup"}, {"pickup_onion"}),
]

CONFLICT_PATTERNS = [
    "both_pickup_onion",
    "both_pickup_dish",
    "both_wait",
    "both_target_pot",
    "duplicate_role",
]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _norm_ml(action: Any) -> Optional[str]:
    if action is None:
        return None
    s = str(action).strip()
    if s.startswith("wait"):
        return "wait"
    return s


def _collect_completed(step: Dict[str, Any]) -> List[str]:
    out = []
    for a in step.get("completed_ml_actions") or []:
        if a is not None:
            n = _norm_ml(a)
            if n and n not in out:
                out.append(n if n != "wait" else str(a))
    return out


def _agent_ml_pair(step: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    cur = step.get("agent_current_ml_actions") or {}
    p0 = _norm_ml(cur.get("player_0"))
    p1 = _norm_ml(cur.get("player_1"))
    return p0, p1


def normalize_failure_reason(text: Any) -> str:
    if not text:
        return "unknown"
    t = str(text).lower()
    if "hand is not empty" in t or "hand not empty" in t or "cannot pickup" in t and "not empty" in t:
        return "hand_not_empty"
    if "not holding dish" in t or "no dish" in t and "hand" in t:
        return "not_holding_dish"
    if "not holding soup" in t or "no soup" in t and "hand" in t:
        return "not_holding_soup"
    if "holding an onion" in t and "pickup" in t and "dish" in t:
        return "hand_not_empty"
    if "not holding onion" in t:
        return "not_holding_onion"
    if "already has 3" in t or "pot already" in t and "full" in t:
        return "pot_already_full"
    if "already cooking" in t or "just started cooking" in t or "not ready yet" in t:
        return "soup_not_ready"
    if "pot is empty" in t or "pot empty" in t:
        return "pot_empty"
    if "blocked" in t or "path" in t:
        return "path_blocked"
    return "unknown"


def compress_segments(segments: List[Dict[str, Any]], max_per_type: int = 3) -> List[Dict[str, Any]]:
    """Keep highest-signal segments per type, then overall cap."""
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for seg in segments:
        by_type.setdefault(seg["segment_type"], []).append(seg)

    def _score(seg: Dict[str, Any]) -> float:
        sig = seg.get("signals") or {}
        if seg["segment_type"] == "reward_segment":
            return float(sig.get("reward_delta") or 0) + len(sig.get("completed_ml_actions") or []) * 2
        if seg["segment_type"] == "failure_segment":
            return float(sig.get("failure_count") or 0) * 3
        if seg["segment_type"] == "stagnation_segment":
            return float(sig.get("wait_count") or 0) + float(sig.get("stagnant_steps") or 0) * 0.5
        if seg["segment_type"] == "coordination_segment":
            r = float(sig.get("reward_delta") or 0)
            return r + (5 if sig.get("pattern") == "complementary_roles" else 2)
        return 1.0

    compact = []
    for stype, group in by_type.items():
        group = sorted(group, key=_score, reverse=True)[:max_per_type]
        compact.extend(group)
    return compact[:12]


def extract_reward_segments(
    summary: Dict[str, Any],
    raw_trace: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    segments = []
    seg_idx = 0
    reward_steps: List[Tuple[int, int, List[str]]] = []

    if raw_trace:
        for step in raw_trace:
            t = int(step.get("timestep", 0))
            r = step.get("reward") or 0
            completed = _collect_completed(step)
            if r and float(r) > 0:
                reward_steps.append((t, int(r), completed))
            elif any(a == "deliver_soup" for a in completed):
                reward_steps.append((t, 20, completed))

    if not reward_steps:
        timeline = summary.get("skill_timeline") or []
        for ev in timeline:
            comp = ev.get("completed_ml_actions") or []
            if any(c == "deliver_soup" for c in comp if c):
                reward_steps.append((int(ev.get("timestep", 0)), 20, [c for c in comp if c]))

    if not reward_steps:
        total = (summary.get("outcome") or {}).get("total_reward") or 0
        if total and int(total) > 0:
            horizon = (summary.get("metadata") or {}).get("horizon") or 400
            reward_steps.append((max(0, horizon - 1), int(total), ["deliver_soup"]))

    for t_reward, r_delta, completed_at_reward in reward_steps:
        t0 = max(0, t_reward - REWARD_WINDOW_BEFORE)
        t1 = t_reward + REWARD_WINDOW_AFTER
        window_completed: List[str] = []
        pattern = "delivery_event"

        if raw_trace:
            for step in raw_trace:
                ts = int(step.get("timestep", 0))
                if t0 <= ts <= t1:
                    window_completed.extend(_collect_completed(step))
            p0, p1 = _agent_ml_pair(
                next((s for s in raw_trace if int(s.get("timestep", 0)) == t_reward), {})
            )
            if "deliver_soup" in window_completed and (
                "put_onion_in_pot" in window_completed or "pickup_onion" in window_completed
            ):
                pattern = "delivery_and_next_pot_start"
            elif "put_onion_in_pot" in window_completed and "deliver_soup" in window_completed:
                pattern = "delivery_and_next_pot_start"
            elif "fill_dish_with_soup" in window_completed and "deliver_soup" in window_completed:
                pattern = "dish_fill_then_delivery"
        else:
            window_completed = list(completed_at_reward)
            if "deliver_soup" in window_completed:
                pattern = "delivery_event"

        uniq = []
        for x in window_completed:
            if x not in uniq:
                uniq.append(x)

        summary_text = (
            f"Reward +{r_delta} near timestep {t_reward}. "
            f"Team completed: {', '.join(uniq) or 'deliver_soup'}. "
        )
        if pattern == "delivery_and_next_pot_start":
            summary_text += (
                "One agent delivered soup while the other advanced the next pot cycle "
                "(put onion or prepared next ingredients)."
            )
        else:
            summary_text += "Coordinated soup delivery pipeline activity before scoring."

        segments.append(
            make_candidate_segment(
                segment_id=f"seg_reward_{seg_idx:04d}",
                segment_type="reward_segment",
                timestep_range=[t0, t1],
                summary=summary_text,
                signals={
                    "reward_delta": r_delta,
                    "completed_ml_actions": uniq,
                    "pattern": pattern,
                },
            )
        )
        seg_idx += 1

    return segments


def extract_failure_segments(summary: Dict[str, Any]) -> List[Dict[str, Any]]:
    segments = []
    failures = list(summary.get("failure_events") or [])

    logs = summary.get("proagent_logs") or {}
    for pk in ("player_0", "player_1"):
        for entry in (logs.get(pk) or {}).get("episode_decision_log") or []:
            if entry.get("event") == "validation_failure":
                failures.append(
                    {
                        "player": pk,
                        "timestep": entry.get("timestep"),
                        "failed_skill": entry.get("failed_skill"),
                        "failure_reason": entry.get("failure_reason"),
                    }
                )

    if not failures:
        return segments

    by_pattern: Dict[str, Dict[str, Any]] = {}
    for fe in failures:
        skill = _norm_ml(fe.get("failed_skill")) or "unknown"
        reason = normalize_failure_reason(fe.get("failure_reason"))
        key = f"{skill}|{reason}"
        bucket = by_pattern.setdefault(
            key,
            {
                "failed_skills": [],
                "reasons": [],
                "timesteps": [],
                "count": 0,
            },
        )
        bucket["count"] += 1
        if skill not in bucket["failed_skills"]:
            bucket["failed_skills"].append(skill)
        if reason not in bucket["reasons"]:
            bucket["reasons"].append(reason)
        ts = fe.get("timestep")
        if ts is not None:
            bucket["timesteps"].append(int(ts))

    for i, (key, bucket) in enumerate(sorted(by_pattern.items(), key=lambda x: -x[1]["count"])):
        ts_list = bucket["timesteps"]
        t0 = min(ts_list) if ts_list else 0
        t1 = max(ts_list) if ts_list else t0
        pattern = "repeated_invalid_skill_selection" if bucket["count"] >= 2 else "invalid_skill_selection"
        segments.append(
            make_candidate_segment(
                segment_id=f"seg_failure_{i:04d}",
                segment_type="failure_segment",
                timestep_range=[t0, max(t1, t0)],
                summary=(
                    f"Agents repeatedly selected skills whose preconditions were not satisfied "
                    f"({', '.join(bucket['failed_skills'][:3])}). "
                    f"Normalized reasons: {', '.join(bucket['reasons'][:4])}."
                ),
                signals={
                    "failure_count": bucket["count"],
                    "failed_skills": bucket["failed_skills"],
                    "pattern": pattern,
                    "normalized_failure_reasons": bucket["reasons"],
                },
            )
        )
    return segments


def _is_cooking_wait_window(raw_trace: List[Dict[str, Any]], t0: int, t1: int) -> bool:
    """Heuristic: long wait while pot cooking and teammate on dish/delivery path."""
    cooking = False
    teammate_progress = False
    for step in raw_trace:
        ts = int(step.get("timestep", 0))
        if not (t0 <= ts <= t1):
            continue
        ss = (step.get("state") or {}).get("state_string") or ""
        if "cooking" in ss.lower() or "o" in ss and "P" in ss:
            cooking = True
        p0, p1 = _agent_ml_pair(step)
        if any(x in ("pickup_dish", "fill_dish_with_soup", "deliver_soup") for x in (p0, p1)):
            teammate_progress = True
    return cooking and teammate_progress


def extract_stagnation_segments(
    summary: Dict[str, Any],
    raw_trace: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    if not raw_trace:
        return []

    segments = []
    n = len(raw_trace)
    i = 0
    seg_idx = 0

    while i < n:
        step = raw_trace[i]
        t_start = int(step.get("timestep", i))
        p0, p1 = _agent_ml_pair(step)
        same_ml = p0 == p1 or (p0 and p1 and p0 == p1)

        run_len = 1
        wait_count = 1 if p0 == "wait" or p1 == "wait" else 0
        no_complete = 0 if _collect_completed(step) else 1
        frozen_pos = True
        prev_players = (step.get("state") or {}).get("players")

        j = i + 1
        while j < n:
            nxt = raw_trace[j]
            c0, c1 = _agent_ml_pair(nxt)
            if c0 != p0 or c1 != p1:
                break
            run_len += 1
            if c0 == "wait" or c1 == "wait":
                wait_count += 1
            if not _collect_completed(nxt):
                no_complete += 1
            if (nxt.get("state") or {}).get("players") != prev_players:
                frozen_pos = False
            j += 1

        t_end = int(raw_trace[j - 1].get("timestep", j - 1))
        trigger = False
        pattern = None

        if run_len >= STAGNATION_SAME_ML_STEPS and frozen_pos:
            trigger = True
            pattern = "frozen_same_ml_action"
        elif no_complete >= STAGNATION_NO_COMPLETE_STEPS and run_len >= STAGNATION_NO_COMPLETE_STEPS:
            trigger = True
            pattern = "no_progress_window"
        elif wait_count >= STAGNATION_WAIT_REPEAT and run_len >= STAGNATION_WAIT_REPEAT:
            if not _is_cooking_wait_window(raw_trace, t_start, t_end):
                trigger = True
                pattern = "long_wait_without_clear_role"

        if trigger and pattern:
            segments.append(
                make_candidate_segment(
                    segment_id=f"seg_stagnation_{seg_idx:04d}",
                    segment_type="stagnation_segment",
                    timestep_range=[t_start, t_end],
                    summary=(
                        f"Low team progress from timestep {t_start} to {t_end}: "
                        f"limited completed actions, repeated waits or unchanged high-level plans."
                    ),
                    signals={
                        "wait_count": wait_count,
                        "reward_delta": 0,
                        "completed_action_count": run_len - no_complete,
                        "stagnant_steps": run_len,
                        "pattern": pattern,
                    },
                )
            )
            seg_idx += 1
            i = j
        else:
            i += 1

    return segments


def extract_coordination_segments(
    summary: Dict[str, Any],
    raw_trace: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    segments = []
    seg_idx = 0

    def _scan_window(steps: List[Dict[str, Any]], t0: int, t1: int) -> Dict[str, Any]:
        completed = []
        rewards = 0
        p0_actions, p1_actions = set(), set()
        for step in steps:
            ts = int(step.get("timestep", 0))
            if not (t0 <= ts <= t1):
                continue
            completed.extend(_collect_completed(step))
            rewards += int(step.get("reward") or 0)
            a0, a1 = _agent_ml_pair(step)
            if a0:
                p0_actions.add(a0)
            if a1:
                p1_actions.add(a1)
        return {
            "completed": completed,
            "reward": rewards,
            "p0": p0_actions,
            "p1": p1_actions,
        }

    windows: List[Tuple[int, int]] = []
    if raw_trace:
        for step in raw_trace:
            if int(step.get("reward") or 0) > 0:
                t = int(step.get("timestep", 0))
                windows.append((max(0, t - 8), t + 2))
    if not windows and raw_trace:
        windows.append((0, min(40, len(raw_trace) - 1)))

    for t0, t1 in windows[:3]:
        if not raw_trace:
            break
        info = _scan_window(raw_trace, t0, t1)
        comp_set = set(info["completed"])
        complementary = False
        conflict = False
        pattern = None

        for s0, s1 in COMPLEMENTARY_PAIRS:
            if (s0 & comp_set) and (s1 & comp_set):
                complementary = True
                pattern = "complementary_roles"
                break
            if (s1 & comp_set) and (s0 & comp_set):
                complementary = True
                pattern = "complementary_roles"
                break

        if info["p0"] == info["p1"] and "pickup_onion" in info["p0"]:
            conflict = True
            pattern = "both_pickup_onion"
        if info["p0"] == {"wait"} and info["p1"] == {"wait"}:
            conflict = True
            pattern = "both_wait"

        if complementary and info["reward"] > 0:
            segments.append(
                make_candidate_segment(
                    segment_id=f"seg_coord_{seg_idx:04d}",
                    segment_type="coordination_segment",
                    timestep_range=[t0, t1],
                    summary=(
                        "The two agents took complementary roles in a scoring window "
                        f"(completed: {', '.join(sorted(comp_set))})."
                    ),
                    signals={
                        "pattern": pattern or "complementary_roles",
                        "completed_ml_actions": list(comp_set),
                        "reward_delta": info["reward"],
                    },
                )
            )
            seg_idx += 1
        elif conflict and info["reward"] == 0:
            segments.append(
                make_candidate_segment(
                    segment_id=f"seg_coord_{seg_idx:04d}",
                    segment_type="coordination_segment",
                    timestep_range=[t0, t1],
                    summary=(
                        f"Both agents followed a conflicting pattern ({pattern}) "
                        "without team scoring in this window."
                    ),
                    signals={
                        "pattern": pattern,
                        "completed_ml_actions": list(comp_set),
                        "reward_delta": 0,
                    },
                )
            )
            seg_idx += 1

    return segments


def extract_candidate_segments(
    summary: Dict[str, Any],
    raw_trace: Optional[List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    segments = []
    segments.extend(extract_reward_segments(summary, raw_trace))
    segments.extend(extract_failure_segments(summary))
    segments.extend(extract_stagnation_segments(summary, raw_trace))
    segments.extend(extract_coordination_segments(summary, raw_trace))
    return compress_segments(segments)
