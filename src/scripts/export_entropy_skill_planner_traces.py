#!/usr/bin/env python3
"""
Export entropy-communication and skill-injected planner traces from a run log_dir.

Writes per episode:
  - episode_{id}_entropy_comm_trace.jsonl   (all lite planner calls with entropy)
  - episode_{id}_skill_injected_planner.jsonl (subset: skill injected)
  - episode_{id}_entropy_comm_summary.json  (mode counts + transitions)

Also merges run-level:
  - entropy_comm_debug.jsonl (all episodes, if missing from live run)

Usage (from src/):
  python scripts/export_entropy_skill_planner_traces.py \\
    --log_dir Test_entropy_1/coordination_ring_200_ProAgent_ProAgent_3ep
  python scripts/export_entropy_skill_planner_traces.py --log_dir ... --episode 1
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import importlib.util

_export_path = os.path.join(_SRC, "episode_logging", "entropy_comm_export.py")
_spec = importlib.util.spec_from_file_location("entropy_comm_export", _export_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
build_rows_from_llm_io_path = _mod.build_rows_from_llm_io_path
build_rows_from_summary_proagent_logs = _mod.build_rows_from_summary_proagent_logs
filter_skill_injected_rows = _mod.filter_skill_injected_rows
summarize_entropy_trace = _mod.summarize_entropy_trace
write_jsonl = _mod.write_jsonl


def _find_episode_ids(log_dir: str) -> list[int]:
    ids = []
    for path in glob.glob(os.path.join(log_dir, "episode_*_llm_io.jsonl")):
        m = re.search(r"episode_(\d+)_llm_io", path)
        if m:
            ids.append(int(m.group(1)))
    return sorted(set(ids))


def export_episode(log_dir: str, episode_id: int) -> dict:
    tag = f"{int(episode_id):03d}"
    llm_io = os.path.join(log_dir, f"episode_{tag}_llm_io.jsonl")
    summary_path = os.path.join(log_dir, f"episode_{tag}_summary.json")

    if os.path.isfile(llm_io):
        rows = build_rows_from_llm_io_path(llm_io)
    elif os.path.isfile(summary_path):
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)
        rows = build_rows_from_summary_proagent_logs(summary)
    else:
        raise FileNotFoundError(
            f"No episode_{tag}_llm_io.jsonl or episode_{tag}_summary.json under {log_dir}"
        )

    skill_rows = filter_skill_injected_rows(rows)
    summary = summarize_entropy_trace(rows)
    summary["episode_id"] = episode_id
    summary["log_dir"] = log_dir

    ent_path = os.path.join(log_dir, f"episode_{tag}_entropy_comm_trace.jsonl")
    skill_path = os.path.join(log_dir, f"episode_{tag}_skill_injected_planner.jsonl")
    sum_path = os.path.join(log_dir, f"episode_{tag}_entropy_comm_summary.json")

    write_jsonl(ent_path, rows)
    write_jsonl(skill_path, skill_rows)
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {
        "episode_id": episode_id,
        "entropy_comm_trace": ent_path,
        "skill_injected_planner": skill_path,
        "entropy_comm_summary": sum_path,
        "planner_calls": len(rows),
        "skill_injected_calls": len(skill_rows),
        "comm_mode_counts": summary.get("comm_mode_counts"),
    }


def main():
    parser = argparse.ArgumentParser(description="Export entropy/skill planner traces")
    parser.add_argument("--log_dir", required=True, help="Experiment log directory")
    parser.add_argument(
        "--episode",
        type=int,
        default=None,
        help="Single episode id (default: all found)",
    )
    parser.add_argument(
        "--merge_debug",
        action="store_true",
        help="Also write log_dir/entropy_comm_debug.jsonl from all entropy rows",
    )
    args = parser.parse_args()
    log_dir = os.path.abspath(args.log_dir)
    if not os.path.isdir(log_dir):
        raise SystemExit(f"Not a directory: {log_dir}")

    ep_ids = [args.episode] if args.episode is not None else _find_episode_ids(log_dir)
    if not ep_ids:
        raise SystemExit(f"No episode_*_llm_io.jsonl under {log_dir}")

    reports = []
    all_rows = []
    for eid in ep_ids:
        rep = export_episode(log_dir, eid)
        reports.append(rep)
        print(
            f"[ep{eid}] planner={rep['planner_calls']} "
            f"skill_injected={rep['skill_injected_calls']} "
            f"modes={rep['comm_mode_counts']}"
        )
        print(f"  -> {rep['skill_injected_planner']}")

    if args.merge_debug:
        for eid in ep_ids:
            tag = f"{int(eid):03d}"
            path = os.path.join(log_dir, f"episode_{tag}_entropy_comm_trace.jsonl")
            if os.path.isfile(path):
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            all_rows.append(json.loads(line))
        debug_path = os.path.join(log_dir, "entropy_comm_debug.jsonl")
        write_jsonl(debug_path, all_rows)
        print(f"[merge] {debug_path} ({len(all_rows)} rows)")

    manifest_path = os.path.join(log_dir, "entropy_export_report.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump({"log_dir": log_dir, "episodes": reports}, f, indent=2)
    print(f"[done] report -> {manifest_path}")


if __name__ == "__main__":
    main()
