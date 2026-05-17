#!/usr/bin/env python3
"""Print ProAgent component I/O timeline from episode_summary.json (+ optional raw trace)."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def print_section(title):
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def dump_llm_log(player_key, logs):
    print_section(f"{player_key} — episode_llm_log (Planner / Explainer 每次调用)")
    if not logs:
        print("(empty — 本局没有记录到 LLM 调用)")
        return
    for i, entry in enumerate(logs):
        print(f"\n--- call #{i+1} | module={entry.get('module')} | timestep={entry.get('timestep')} ---")
        print("[INPUT / prompt]")
        print(entry.get("prompt", "")[:2000])
        if len(str(entry.get("prompt", ""))) > 2000:
            print("... (truncated)")
        print("\n[OUTPUT / response]")
        print(entry.get("response", ""))
        print(f"\n[parsed] {entry.get('parsed_ml_action')} -> current_ml_action={entry.get('current_ml_action')}")
        if entry.get("failed_skill"):
            print(f"[failed_skill] {entry.get('failed_skill')}")
            print(f"[failure_reason] {str(entry.get('failure_reason', ''))[:500]}")


def dump_dialog(player_key, dialog, label):
    print_section(f"{player_key} — {label}")
    if not dialog:
        print("(empty)")
        return
    for i, msg in enumerate(dialog):
        role = msg.get("role", "?")
        content = msg.get("content", "")
        print(f"\n--- {label} #{i+1} role={role} ---")
        print(content[:1500])
        if len(content) > 1500:
            print("... (truncated)")


def dump_llm_io_jsonl(path):
    if not path or not os.path.exists(path):
        return
    print_section("episode_*_llm_io.jsonl (Planner/Explainer 完整 messages I/O)")
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 25:
                print(f"... ({i}+ lines truncated)")
                break
            entry = json.loads(line)
            print(
                f"\n--- llm #{i+1} P{entry.get('player_id')} t={entry.get('timestep')} "
                f"{entry.get('module')} ---"
            )
            print(f"role: {entry.get('component_role')}")
            inp = entry.get("input") or {}
            out = entry.get("output") or {}
            msgs = inp.get("messages") or []
            print(f"[input] {len(msgs)} messages")
            if inp.get("state_prompt"):
                print("[state_prompt]", str(inp.get("state_prompt"))[:600])
            print("[output raw_text]", str(out.get("raw_text") or out.get("response") or "")[:900])
            if out.get("parsed_ml_action"):
                print("[parsed_ml_action]", out.get("parsed_ml_action"))


def dump_timeline_from_trace(raw_path, max_rows=15):
    if not raw_path or not os.path.exists(raw_path):
        return
    print_section(f"raw_trace 抽样 (前5步 + t=3附近 + 最后3步)")
    with open(raw_path, "r", encoding="utf-8") as f:
        rows = [json.loads(l) for l in f]
    indices = list(range(min(5, len(rows))))
    for t in (3, 4, 5, 10, 50, 90):
        if t < len(rows) and t not in indices:
            indices.append(t)
    indices.extend(range(max(0, len(rows) - 3), len(rows)))
    indices = sorted(set(indices))
    for i in indices:
        r = rows[i]
        print(
            f"\nt={r.get('timestep')} reward={r.get('reward')} "
            f"joint={r.get('joint_action')} "
            f"ml={r.get('agent_current_ml_actions')} "
            f"completed={r.get('completed_ml_actions')}"
        )


def main():
    parser = argparse.ArgumentParser(description="Dump ProAgent planner/explainer I/O from episode logs")
    parser.add_argument("summary_path", help="episode_XXX_summary.json")
    parser.add_argument("--raw-trace", default=None, help="episode_XXX_raw_trace.jsonl")
    args = parser.parse_args()

    summary = load_json(args.summary_path)
    log_dir = os.path.dirname(args.summary_path)
    eid = summary.get("episode_id", 0)
    raw_path = args.raw_trace
    if raw_path is None:
        cand = os.path.join(log_dir, f"episode_{int(eid):03d}_raw_trace.jsonl")
        raw_path = cand if os.path.exists(cand) else None
    llm_io_path = os.path.join(log_dir, f"episode_{int(eid):03d}_llm_io.jsonl")
    if not os.path.exists(llm_io_path):
        llm_io_path = None

    md = summary.get("metadata") or {}
    oc = summary.get("outcome") or {}
    print_section("Episode meta")
    print(
        f"layout={md.get('layout')} p0={md.get('p0_algo')} p1={md.get('p1_algo')} "
        f"horizon={md.get('horizon')} total_reward={oc.get('total_reward')} "
        f"prompt_level={(md.get('variant') or {}).get('prompt_level')}"
    )

    logs = summary.get("proagent_logs") or {}
    for pk in ("player_0", "player_1"):
        pl = logs.get(pk) or {}
        dump_llm_log(pk, pl.get("episode_llm_log") or [])
        dump_dialog(pk, pl.get("planner_dialog_history") or [], "planner_dialog_history")
        dump_dialog(pk, pl.get("explainer_dialog_history") or [], "explainer_dialog_history")

    print_section("failure_events (summary 汇总)")
    fe = summary.get("failure_events") or []
    if not fe:
        print("(empty — 本局 Verificator 未触发 Explainer 链，或失败未写入 failure_events)")
    else:
        for e in fe:
            print(e)

    dump_llm_io_jsonl(llm_io_path)
    ext = summary.get("skill_graph_extraction")
    if ext:
        print_section("skill_graph_extraction (from summary)")
        print(json.dumps(ext, indent=2)[:3000])
    dump_timeline_from_trace(raw_path)

    print_section("Planner 何时会被调用（代码逻辑提醒）")
    print(
        """
1. current_ml_action is None  -> generate_ml_action() [Planner]
2. skill 完成 check_current_ml_action_done -> success_feedback -> generate_ml_action()
3. validate_current_ml_action 失败 -> Explainer -> generate_ml_action()（最多约3次后 wait(1)）
4. 其余 timestep 只用 Controller 执行 current_ml_action，不再调 Planner

重要：执行层卡住（走不动/交互失败）但 validate 仍通过时，不会走 2 或 3，Planner 不会再被调用。
"""
    )


if __name__ == "__main__":
    main()
