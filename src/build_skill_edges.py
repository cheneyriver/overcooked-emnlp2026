#!/usr/bin/env python3
"""CLI: build prerequisite / improves / co_occurs_with edges in skill_graph.json."""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from distutils.util import strtobool

from skill_graph.skill_edge_builder import build_skill_edges


def boolean_argument(value):
    return bool(strtobool(value))


def main():
    parser = argparse.ArgumentParser(
        description="Build skill graph edges (prerequisite / improves / co_occurs_with)",
    )
    parser.add_argument(
        "skill_graph_path",
        help="Path to skill_graph.json (nodes required)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output path; default overwrites skill_graph_path",
    )
    parser.add_argument(
        "--use-llm",
        type=boolean_argument,
        default=True,
        help="Use LLM to judge edges (default: true); false uses rule fallback only",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=0.6,
        help="Minimum confidence to save an edge (default: 0.6)",
    )
    parser.add_argument(
        "--max-candidate-pairs",
        type=int,
        default=None,
        help="Cap candidate pairs by overlap score (default: all qualifying pairs)",
    )
    parser.add_argument("--gpt-model", default="gpt-3.5-turbo")
    args = parser.parse_args()

    if not os.path.isfile(args.skill_graph_path):
        print(f"Error: file not found: {args.skill_graph_path}", file=sys.stderr)
        sys.exit(1)

    summary = build_skill_edges(
        args.skill_graph_path,
        output_path=args.output,
        use_llm=args.use_llm,
        confidence_threshold=args.confidence_threshold,
        max_candidate_pairs=args.max_candidate_pairs,
        gpt_model=args.gpt_model,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
