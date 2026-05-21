#!/usr/bin/env python3
"""Export skill graph node/edge timeline for a finished experiment directory."""

from __future__ import annotations

import argparse
import json
import os
import sys

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from skill_graph.export_skill_graph_timeline import export_skill_graph_timeline


def _load_manifest(log_dir: str) -> dict:
    path = os.path.join(log_dir, "experiment_manifest.json")
    if not os.path.isfile(path):
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Merge per-episode skill graph snapshots into one timeline JSON.",
    )
    parser.add_argument(
        "log_dir",
        help="Experiment folder, e.g. experiments/20260519..._FCP_FCP_5numep",
    )
    parser.add_argument("--layout", "-l", type=str, default=None)
    parser.add_argument("--p0", type=str, default=None)
    parser.add_argument("--p1", type=str, default=None)
    args = parser.parse_args()

    log_dir = os.path.abspath(args.log_dir)
    manifest = _load_manifest(log_dir)
    variant = manifest.get("variant") or {}
    layout = args.layout or variant.get("layout")
    p0 = args.p0 or variant.get("p0")
    p1 = args.p1 or variant.get("p1")
    if not (layout and p0 and p1):
        raise SystemExit(
            "Need layout/p0/p1 from experiment_manifest.json or CLI "
            "(--layout --p0 --p1)."
        )

    merged_path, compact_path = export_skill_graph_timeline(
        log_dir,
        layout=layout,
        p0_algo=p0,
        p1_algo=p1,
        variant=variant,
    )
    print(f"[SkillGraphTimeline] merged -> {merged_path}")
    print(f"[SkillGraphTimeline] compact -> {compact_path}")


if __name__ == "__main__":
    main()
