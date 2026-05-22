"""
Episode evidence collector for Skill Graph extraction and ProAgent audit.

Writes per-episode (see episode_logging/manifest.py):
  - episode_{id:03d}_summary.json           — metadata, outcome, aggregated ProAgent logs
  - episode_{id:03d}_llm_io.jsonl           — every Planner/Explainer call (full messages I/O)
  - episode_{id:03d}_component_trace.jsonl  — per-timestep Controller trace per ProAgent
  - episode_{id:03d}_belief_trace.jsonl     — belief events, only when belief actually runs
  - episode_{id:03d}_entropy_comm_trace.jsonl — entropy + comm mode per lite planner call
  - episode_{id:03d}_skill_injected_planner.jsonl — subset where skill was injected
  - episode_{id:03d}_entropy_comm_summary.json — mode counts and transitions
  - episode_{id:03d}_skill_extraction.json  — Skill Graph extraction input/output (if run)
  - skill_nodes_episode_{id:03d}.json       — extracted case-based skill nodes
"""

import json
import os
from enum import Enum
from typing import Any, Dict, List

import numpy as np

from overcooked_ai_py.mdp.actions import Action

from .manifest import build_logging_index, build_experiment_manifest, episode_file_names


def safe_jsonable(obj):
    """Recursively convert objects to JSON-serializable structures."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, float)):
        return obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return safe_jsonable(obj.tolist())
    if isinstance(obj, Enum):
        return obj.name if hasattr(obj, "name") else str(obj)
    if isinstance(obj, dict):
        return {str(k): safe_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [safe_jsonable(v) for v in obj]
    return str(obj)


def _joint_action_to_list(joint_action):
    if joint_action is None:
        return None
    try:
        return [Action.to_char(a) for a in joint_action]
    except Exception:
        return [safe_jsonable(a) for a in joint_action]


def _get_agent_current_ml_actions(agents):
    out = {"player_0": None, "player_1": None}
    if agents is None:
        return out
    for idx, agent in enumerate(agents[:2]):
        key = f"player_{idx}"
        if agent is not None and hasattr(agent, "current_ml_action"):
            out[key] = getattr(agent, "current_ml_action", None)
    return out


def _serialize_state(state, env=None):
    if state is None:
        return None
    rec = {
        "timestep": getattr(state, "timestep", None),
        "state_string": None,
        "players": None,
        "objects": None,
        "order_list": None,
        "ml_actions": None,
    }
    try:
        if env is not None and hasattr(env, "mdp") and hasattr(env.mdp, "state_string"):
            rec["state_string"] = env.mdp.state_string(state).replace("ø", "o")
    except Exception:
        pass
    try:
        rec["players"] = str(state.players)
    except Exception:
        pass
    try:
        rec["objects"] = str(state.objects)
    except Exception:
        pass
    try:
        ol = getattr(state, "order_list", None)
        rec["order_list"] = safe_jsonable(ol) if ol is not None else None
    except Exception:
        pass
    try:
        rec["ml_actions"] = safe_jsonable(getattr(state, "ml_actions", None))
    except Exception:
        pass
    return rec


def is_proagent_like(agent):
    if agent is None:
        return False
    if hasattr(agent, "planner") or hasattr(agent, "teammate_ml_actions_dict"):
        return True
    return "Pro" in type(agent).__name__


def serialize_agent_log(agent, player_id):
    """Snapshot ProAgent internal state before reset clears dialog / dicts."""
    base = {
        "player_id": player_id,
        "is_proagent": is_proagent_like(agent),
        "teammate_real_behavior": None,
        "teammate_inferred_intention": None,
        "planner_dialog_history": [],
        "explainer_dialog_history": [],
        "episode_llm_log": [],
        "episode_decision_log": [],
        "episode_controller_log": [],
        "episode_belief_log": [],
        "episode_entropy_comm_trace": [],
        "current_ml_action": None,
    }
    if agent is None or not base["is_proagent"]:
        return base

    try:
        base["teammate_real_behavior"] = safe_jsonable(
            getattr(agent, "teammate_ml_actions_dict", None) or {}
        )
    except Exception:
        base["teammate_real_behavior"] = {}

    try:
        base["teammate_inferred_intention"] = safe_jsonable(
            getattr(agent, "teammate_intentions_dict", None) or {}
        )
    except Exception:
        base["teammate_inferred_intention"] = {}

    try:
        if hasattr(agent, "planner"):
            base["planner_dialog_history"] = safe_jsonable(
                getattr(agent.planner, "dialog_history_list", None) or []
            )
    except Exception:
        pass

    try:
        if hasattr(agent, "explainer"):
            base["explainer_dialog_history"] = safe_jsonable(
                getattr(agent.explainer, "dialog_history_list", None) or []
            )
    except Exception:
        pass

    try:
        base["episode_llm_log"] = safe_jsonable(
            getattr(agent, "episode_llm_log", None) or []
        )
    except Exception:
        pass

    try:
        base["episode_decision_log"] = safe_jsonable(
            getattr(agent, "episode_decision_log", None) or []
        )
    except Exception:
        pass

    try:
        base["episode_controller_log"] = safe_jsonable(
            getattr(agent, "episode_controller_log", None) or []
        )
    except Exception:
        pass

    try:
        base["episode_belief_log"] = safe_jsonable(
            getattr(agent, "episode_belief_log", None) or []
        )
    except Exception:
        pass

    try:
        base["episode_entropy_comm_trace"] = safe_jsonable(
            getattr(agent, "episode_entropy_comm_trace", None) or []
        )
    except Exception:
        pass

    try:
        base["current_ml_action"] = getattr(agent, "current_ml_action", None)
    except Exception:
        pass

    return base


def _build_belief_summary(proagent_logs, variant=None):
    """Episode-level belief config + whether belief actually ran."""
    v = variant or {}
    prompt_level = v.get("prompt_level")
    br_flag = v.get("belief_revision")
    active = prompt_level == "l3-aip" and bool(br_flag)
    return {
        "prompt_level": prompt_level,
        "belief_revision_flag": br_flag,
        "belief_revision_active": active,
        "note": (
            "belief_prompt is only built when prompt_level=l3-aip and belief_revision=true; "
            "l2-ap runs ignore -br even if set true"
        ),
    }


def _build_belief_corrections(proagent_logs):
    """Rough alignment of inferred intention vs observed teammate behavior."""
    corrections = []
    for player_key, log in proagent_logs.items():
        if not log.get("is_proagent"):
            continue
        real = log.get("teammate_real_behavior") or {}
        inferred = log.get("teammate_inferred_intention") or {}
        if not isinstance(real, dict) or not isinstance(inferred, dict):
            continue
        for ts, observed in real.items():
            intention = inferred.get(ts)
            if intention is None:
                continue
            if str(observed) != str(intention):
                corrections.append(
                    safe_jsonable(
                        {
                            "player": player_key,
                            "timestep": ts,
                            "observed": observed,
                            "inferred": intention,
                        }
                    )
                )
    return corrections


def _build_failure_events(proagent_logs):
    events = []
    for player_key, log in proagent_logs.items():
        for entry in log.get("episode_llm_log") or []:
            if not isinstance(entry, dict):
                continue
            if entry.get("module") == "explainer":
                events.append(
                    safe_jsonable(
                        {
                            "player": player_key,
                            "timestep": entry.get("timestep"),
                            "failed_skill": entry.get("failed_skill"),
                            "failure_reason": entry.get("failure_reason")
                            or entry.get("response"),
                        }
                    )
                )
    return events


def _build_skill_timeline(raw_steps):
    """Record changes in current/completed ML actions across timesteps."""
    timeline = []
    prev_current = None
    prev_completed = None
    for step in raw_steps:
        current = step.get("agent_current_ml_actions")
        completed = step.get("completed_ml_actions")
        if current == prev_current and completed == prev_completed:
            continue
        timeline.append(
            safe_jsonable(
                {
                    "timestep": step.get("timestep"),
                    "player_0_current_ml_action": (current or {}).get("player_0"),
                    "player_1_current_ml_action": (current or {}).get("player_1"),
                    "completed_ml_actions": completed,
                }
            )
        )
        prev_current = current
        prev_completed = completed
    return timeline


class EpisodeRecorder:
    """Collects full episode evidence for downstream Skill Graph extraction."""

    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.raw_steps = []
        self.summary = {}
        self._episode_id = None
        self._horizon = None
        self._last_done = False
        self._last_env_info = {}

    def start_episode(
        self,
        episode_id,
        layout,
        horizon,
        p0_algo,
        p1_algo,
        variant=None,
        mdp=None,
        skill_load_info=None,
    ):
        self._episode_id = episode_id
        self._horizon = horizon
        self._last_done = False
        self._last_env_info = {}
        self.raw_steps = []
        self.summary = {
            "episode_id": episode_id,
            "metadata": safe_jsonable(
                {
                    "layout": layout,
                    "horizon": horizon,
                    "p0_algo": p0_algo,
                    "p1_algo": p1_algo,
                    "variant": variant,
                    "mdp_layout_name": getattr(mdp, "layout_name", None)
                    if mdp is not None
                    else None,
                }
            ),
            "outcome": {},
            "proagent_logs": {
                "player_0": serialize_agent_log(None, 0),
                "player_1": serialize_agent_log(None, 1),
            },
            "skill_timeline": [],
            "belief_summary": {},
            "belief_corrections": [],
            "failure_events": [],
            "communication_trace": [],
            "skill_proposals": [],
            "edge_proposals": [],
            "skill_graph_extraction": None,
            "skill_load_info": safe_jsonable(skill_load_info) if skill_load_info else None,
            "logging_index": build_logging_index(episode_id),
        }

    def attach_skill_graph_extraction(self, extraction_record: Dict[str, Any]):
        """Attach Skill Node Extraction I/O after pipeline runs."""
        self.summary["skill_graph_extraction"] = safe_jsonable(extraction_record)

    def record_step(
        self,
        t,
        state,
        joint_action,
        next_state,
        reward,
        done,
        env_info,
        agents=None,
        env=None,
    ):
        self._last_done = bool(done)
        self._last_env_info = env_info if isinstance(env_info, dict) else {}

        completed = None
        try:
            if next_state is not None and hasattr(next_state, "ml_actions"):
                completed = safe_jsonable(next_state.ml_actions)
            elif isinstance(next_state, dict) and "ml_actions" in next_state:
                completed = safe_jsonable(next_state["ml_actions"])
        except Exception:
            completed = None

        step = safe_jsonable(
            {
                "episode_id": self._episode_id,
                "timestep": t,
                "state": _serialize_state(state, env=env),
                "joint_action": _joint_action_to_list(joint_action),
                "next_state": _serialize_state(next_state, env=env),
                "reward": reward,
                "done": done,
                "env_info": env_info,
                "completed_ml_actions": completed,
                "agent_current_ml_actions": _get_agent_current_ml_actions(agents),
            }
        )
        self.raw_steps.append(step)

    def finish_episode(self, total_reward, agents=None, env=None):
        episode_length = len(self.raw_steps)
        done = self._last_done

        soups_delivered_estimate = None
        try:
            ep_info = self._last_env_info.get("episode", {})
            if isinstance(ep_info, dict) and "ep_sparse_r" in ep_info:
                sparse = ep_info["ep_sparse_r"]
                soups_delivered_estimate = int(sparse // 20) if sparse else 0
        except Exception:
            pass
        if soups_delivered_estimate is None:
            try:
                soups_delivered_estimate = int(total_reward // 20)
            except Exception:
                soups_delivered_estimate = 0

        proagent_logs = {}
        if agents is not None:
            for idx in range(min(2, len(agents))):
                proagent_logs[f"player_{idx}"] = serialize_agent_log(agents[idx], idx)
        else:
            proagent_logs = self.summary.get("proagent_logs", {})

        self.summary["outcome"] = safe_jsonable(
            {
                "total_reward": total_reward,
                "soups_delivered_estimate": soups_delivered_estimate,
                "episode_length": episode_length,
                "done": done,
                "horizon": self._horizon,
            }
        )
        self.summary["proagent_logs"] = safe_jsonable(proagent_logs)
        self.summary["skill_timeline"] = _build_skill_timeline(self.raw_steps)
        variant = (self.summary.get("metadata") or {}).get("variant") or {}
        self.summary["belief_summary"] = _build_belief_summary(proagent_logs, variant)
        self.summary["belief_corrections"] = _build_belief_corrections(proagent_logs)
        self.summary["failure_events"] = _build_failure_events(proagent_logs)

    def _write_jsonl(self, path: str, rows: List[Dict[str, Any]]):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(safe_jsonable(row), ensure_ascii=False) + "\n")

    def _remove_file_if_exists(self, path: str):
        if os.path.exists(path):
            os.remove(path)

    def _build_llm_io_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for player_key, log in (self.summary.get("proagent_logs") or {}).items():
            if not log.get("is_proagent"):
                continue
            player_id = log.get("player_id")
            for entry in log.get("episode_llm_log") or []:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    safe_jsonable(
                        {
                            "episode_id": self._episode_id,
                            "player_id": player_id,
                            "player_key": player_key,
                            **entry,
                        }
                    )
                )
        rows.sort(key=lambda r: (r.get("timestep") or 0, r.get("player_id") or 0))
        return rows

    def _save_entropy_comm_artifacts(
        self, names: Dict[str, str], llm_rows: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Write entropy / skill-injected planner sidecars from llm_io rows."""
        result: Dict[str, Any] = {}
        try:
            from .entropy_comm_export import (
                filter_skill_injected_rows,
                row_from_llm_io_entry,
                summarize_entropy_trace,
                write_jsonl,
            )
        except Exception as exc:
            print(f"[EpisodeRecorder] entropy export skipped: {exc}")
            return result

        entropy_rows = []
        for row in llm_rows:
            if (row.get("module") or "") != "planner":
                continue
            normalized = row_from_llm_io_entry(row)
            if normalized:
                entropy_rows.append(normalized)

        if not entropy_rows:
            for player_key, log in (self.summary.get("proagent_logs") or {}).items():
                if not log.get("is_proagent"):
                    continue
                for entry in log.get("episode_entropy_comm_trace") or []:
                    if isinstance(entry, dict):
                        entropy_rows.append(
                            safe_jsonable(
                                {
                                    "episode_id": self._episode_id,
                                    "player_key": player_key,
                                    **entry,
                                }
                            )
                        )

        if not entropy_rows:
            return result

        skill_rows = filter_skill_injected_rows(entropy_rows)
        summary = summarize_entropy_trace(entropy_rows)
        summary["episode_id"] = self._episode_id

        ent_path = os.path.join(self.log_dir, names["entropy_comm_trace"])
        skill_path = os.path.join(self.log_dir, names["skill_injected_planner"])
        sum_path = os.path.join(self.log_dir, names["entropy_comm_summary"])

        write_jsonl(ent_path, entropy_rows)
        write_jsonl(skill_path, skill_rows)
        with open(sum_path, "w", encoding="utf-8") as f:
            json.dump(safe_jsonable(summary), f, indent=2, ensure_ascii=False)

        result["entropy_comm_trace"] = ent_path
        result["skill_injected_planner"] = skill_path
        result["entropy_comm_summary"] = sum_path
        result["entropy_row_count"] = len(entropy_rows)
        result["skill_injected_count"] = len(skill_rows)
        return result

    def _build_belief_trace_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for player_key, log in (self.summary.get("proagent_logs") or {}).items():
            if not log.get("is_proagent"):
                continue
            player_id = log.get("player_id")
            for entry in log.get("episode_belief_log") or []:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    safe_jsonable(
                        {
                            "episode_id": self._episode_id,
                            "player_id": player_id,
                            "player_key": player_key,
                            **entry,
                        }
                    )
                )
        rows.sort(key=lambda r: (r.get("timestep") or 0, r.get("player_id") or 0))
        return rows

    def _build_component_trace_rows(self) -> List[Dict[str, Any]]:
        rows = []
        for player_key, log in (self.summary.get("proagent_logs") or {}).items():
            if not log.get("is_proagent"):
                continue
            player_id = log.get("player_id")
            for entry in log.get("episode_controller_log") or []:
                if not isinstance(entry, dict):
                    continue
                rows.append(
                    safe_jsonable(
                        {
                            "episode_id": self._episode_id,
                            "player_id": player_id,
                            "player_key": player_key,
                            **entry,
                        }
                    )
                )
        rows.sort(key=lambda r: (r.get("timestep") or 0, r.get("player_id") or 0))
        return rows

    def save_episode(self):
        if self._episode_id is None:
            return None, None
        os.makedirs(self.log_dir, exist_ok=True)
        names = episode_file_names(self._episode_id)
        raw_trace_path = os.path.join(self.log_dir, names["raw_trace"])
        summary_path = os.path.join(self.log_dir, names["summary"])
        llm_io_path = os.path.join(self.log_dir, names["llm_io"])
        component_trace_path = os.path.join(self.log_dir, names["component_trace"])
        belief_trace_path = os.path.join(self.log_dir, names["belief_trace"])

        self._remove_file_if_exists(raw_trace_path)
        llm_rows = self._build_llm_io_rows()
        self._write_jsonl(llm_io_path, llm_rows)
        entropy_paths = self._save_entropy_comm_artifacts(names, llm_rows)
        component_rows = self._build_component_trace_rows()
        self._write_jsonl(component_trace_path, component_rows)
        belief_rows = self._build_belief_trace_rows()
        if belief_rows:
            self._write_jsonl(belief_trace_path, belief_rows)
        else:
            self._remove_file_if_exists(belief_trace_path)

        files_present = {
            "summary": True,
            "raw_trace": False,
            "llm_io": bool(llm_rows),
            "component_trace": bool(component_rows),
            "belief_trace": bool(belief_rows),
            "entropy_comm_trace": bool(entropy_paths.get("entropy_comm_trace")),
            "skill_injected_planner": bool(entropy_paths.get("skill_injected_planner")),
            "entropy_comm_summary": bool(entropy_paths.get("entropy_comm_summary")),
            "skill_nodes": False,
            "skill_extraction": bool(self.summary.get("skill_graph_extraction")),
        }
        if self.summary.get("skill_graph_extraction"):
            out = self.summary["skill_graph_extraction"].get("output") or {}
            if out.get("skill_nodes_path"):
                files_present["skill_nodes"] = os.path.exists(
                    os.path.join(self.log_dir, os.path.basename(out["skill_nodes_path"]))
                    if not os.path.isabs(out["skill_nodes_path"])
                    else out["skill_nodes_path"]
                )
        self.summary["logging_index"] = build_logging_index(
            self._episode_id, files_present=files_present
        )

        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(safe_jsonable(self.summary), f, indent=2, ensure_ascii=False)

        print(f"[EpisodeRecorder] saved {summary_path}")
        if entropy_paths.get("entropy_comm_trace"):
            print(
                f"[EpisodeRecorder] saved {entropy_paths['entropy_comm_trace']} "
                f"({entropy_paths.get('entropy_row_count', 0)} rows, "
                f"skill_injected={entropy_paths.get('skill_injected_count', 0)})"
            )
        if llm_rows:
            print(f"[EpisodeRecorder] saved {llm_io_path} ({len(llm_rows)} LLM calls)")
            horizon = (self.summary.get("config") or {}).get("horizon") or 0
            if horizon >= 50 and len(llm_rows) < max(15, horizon // 10):
                print(
                    f"[EpisodeRecorder] WARNING: only {len(llm_rows)} LLM calls for "
                    f"horizon={horizon} — agents may be stuck in wait() without replanning. "
                    f"Inspect {llm_io_path}"
                )
        if component_rows:
            print(f"[EpisodeRecorder] saved {component_trace_path} ({len(component_rows)} controller steps)")
        if belief_rows:
            print(f"[EpisodeRecorder] saved {belief_trace_path} ({len(belief_rows)} belief events)")
        elif (self.summary.get("belief_summary") or {}).get("belief_revision_flag"):
            print(
                "[EpisodeRecorder] belief_trace empty: belief_revision requires "
                "-pl l3-aip (l2-ap ignores -br)"
            )
        return summary_path, None

    def save_summary_after_skill_graph(self):
        """Rewrite summary.json after skill_graph_extraction is attached."""
        if self._episode_id is None:
            return
        names = episode_file_names(self._episode_id)
        summary_path = os.path.join(self.log_dir, names["summary"])
        files_present = (self.summary.get("logging_index") or {}).get("files_written") or {}
        files_present = dict(files_present)
        files_present["skill_extraction"] = bool(self.summary.get("skill_graph_extraction"))
        ext = self.summary.get("skill_graph_extraction") or {}
        out = ext.get("output") or {}
        if out.get("skill_nodes_path"):
            files_present["skill_nodes"] = os.path.exists(out["skill_nodes_path"])
        self.summary["logging_index"] = build_logging_index(
            self._episode_id, files_present=files_present
        )
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(safe_jsonable(self.summary), f, indent=2, ensure_ascii=False)
        print(f"[EpisodeRecorder] updated {summary_path} (skill_graph_extraction)")


def write_experiment_manifest(
    log_dir: str,
    variant: dict,
    episode_records: List[dict],
    skill_node_config=None,
):
    """Write or overwrite experiment_manifest.json at end of run."""
    path = os.path.join(log_dir, "experiment_manifest.json")
    manifest = build_experiment_manifest(
        log_dir,
        safe_jsonable(variant),
        episode_records,
        skill_node_config=safe_jsonable(skill_node_config) if skill_node_config else None,
    )
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[EpisodeRecorder] saved {path}")
    return path
