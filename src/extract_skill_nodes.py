#!/usr/bin/env python3
"""CLI: extract skill nodes from one episode summary (and optional raw trace)."""

import argparse
import os
import sys

# Allow running from repo src/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from skill_graph.skill_extractor import extract_skill_nodes_from_episode


def main():
    parser = argparse.ArgumentParser(description="Extract skill nodes from episode logs")
    parser.add_argument("summary_path", help="Path to episode_XXX_summary.json")
    parser.add_argument("--raw-trace", default=None, help="Path to episode_XXX_raw_trace.jsonl")
    parser.add_argument("-o", "--output", default=None, help="Output JSON path")
    parser.add_argument(
        "--extraction-mode",
        default="llm",
        choices=["llm", "rule_based"],
        help="llm: LLM writes skill nodes from prepared segments (default); rule_based: template ablation",
    )
    parser.add_argument("--gpt-model", default="gpt-3.5-turbo", help="Model for --extraction-mode llm")
    args = parser.parse_args()

    result = extract_skill_nodes_from_episode(
        summary_path=args.summary_path,
        raw_trace_path=args.raw_trace,
        output_path=args.output,
        extraction_mode=args.extraction_mode,
        gpt_model=args.gpt_model,
    )
    out = args.output or os.path.join(
        os.path.dirname(args.summary_path),
        f"skill_nodes_episode_{int(result['episode_id']):03d}.json",
    )
    print(f"Wrote {len(result['skill_nodes'])} skill nodes, {len(result['candidate_segments'])} segments -> {out}")


if __name__ == "__main__":
    main()
