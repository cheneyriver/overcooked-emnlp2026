"""Experiment log layout: file roles and LLM component descriptions."""

from typing import Any, Dict, List, Optional

# Per-episode artifact filenames (episode tag = 000, 001, ...)
EPISODE_FILES = {
    "summary": "episode_{tag}_summary.json",
    "raw_trace": "episode_{tag}_raw_trace.jsonl",
    "llm_io": "episode_{tag}_llm_io.jsonl",
    "component_trace": "episode_{tag}_component_trace.jsonl",
    "belief_trace": "episode_{tag}_belief_trace.jsonl",
    "entropy_comm_trace": "episode_{tag}_entropy_comm_trace.jsonl",
    "skill_injected_planner": "episode_{tag}_skill_injected_planner.jsonl",
    "entropy_comm_summary": "episode_{tag}_entropy_comm_summary.json",
    "skill_nodes": "skill_nodes_episode_{tag}.json",
    "skill_extraction": "episode_{tag}_skill_extraction.json",
}

EXPERIMENT_FILES = {
    "results": "results_*.json",
    "skill_graph": "skill_graph.json",
    "skill_graph_snapshots": "skill_graph_snapshots/",
    "manifest": "experiment_manifest.json",
    "entropy_comm_debug": "entropy_comm_debug.jsonl",
    "entropy_export_report": "entropy_export_report.json",
}

LLM_COMPONENTS = {
    "planner": {
        "when_called": (
            "current_ml_action is None; previous MLA completed; "
            "after Explainer feedback and replan (validate loop)"
        ),
        "role": "Select next middle-level action (pickup_onion, put_onion_in_pot, deliver_soup, ...)",
        "uses_llm": True,
    },
    "explainer": {
        "when_called": "validate_current_ml_action failed (precondition mismatch)",
        "role": "Explain failure; explanation is appended to Planner dialog for replan",
        "uses_llm": True,
    },
    "observation": {
        "when_called": "Every Planner call (inside generate_ml_action)",
        "role": "Build state_prompt from MDP state (no LLM); optional belief_prompt (l3-aip)",
        "uses_llm": False,
    },
    "belief_revision": {
        "when_called": "Only if prompt_level=l3-aip AND --belief_revision true",
        "role": (
            "Prepends belief_prompt to Planner observation: teammate inferred intentions "
            "(from Planner l3-aip output) vs teammate real completed ML actions; "
            "logged in belief_trace.jsonl"
        ),
        "uses_llm": False,
        "note": "With l2-ap, belief_revision flag is ignored; belief_prompt is always empty",
    },
    "verificator": {
        "when_called": "Every action() before Controller",
        "role": "check_current_ml_action_done / validate_current_ml_action (rule-based)",
        "uses_llm": False,
    },
    "controller": {
        "when_called": "Every timestep after MLA is fixed",
        "role": "Motion planning: MLA -> motion goal -> low-level direction/interact",
        "uses_llm": False,
    },
    "skill_graph_extraction": {
        "when_called": "End of episode if --skill_graph true",
        "role": "Rule-based: episode summary + raw trace -> candidate_segments -> skill_nodes",
        "uses_llm": False,
    },
}


def episode_tag(episode_id: int) -> str:
    return f"{int(episode_id):03d}"


def episode_file_names(episode_id: int) -> Dict[str, str]:
    tag = episode_tag(episode_id)
    return {key: pattern.format(tag=tag) for key, pattern in EPISODE_FILES.items()}


def build_logging_index(episode_id: int, files_present: Optional[Dict[str, bool]] = None) -> Dict[str, Any]:
    names = episode_file_names(episode_id)
    index = {
        "episode_id": episode_id,
        "files": names,
        "llm_components": LLM_COMPONENTS,
        "proagent_log_fields": {
            "episode_llm_log": "All Planner/Explainer API calls (also in llm_io.jsonl)",
            "episode_decision_log": "Planner decisions, validation, skill completion",
            "episode_controller_log": "Per-step MLA + motion goal + low-level action",
            "planner_dialog_history": "Full Planner chat history for the episode",
            "explainer_dialog_history": "Full Explainer chat history",
            "episode_belief_log": "Belief / intention snapshots (belief_trace.jsonl)",
            "entropy_comm_trace": "Per-planner entropy + comm mode (episode_*_entropy_comm_trace.jsonl)",
            "skill_injected_planner": "Planner calls with skill injected + entropy (episode_*_skill_injected_planner.jsonl)",
            "entropy_comm_summary": "Mode counts and mode transitions (episode_*_entropy_comm_summary.json)",
            "teammate_real_behavior": "Observed teammate completed ML actions by timestep",
            "teammate_inferred_intention": "Inferred teammate intentions (l3-aip only)",
            "belief_corrections": "Timesteps where inferred != observed",
        },
    }
    if files_present:
        index["files_written"] = files_present
    return index


def build_skill_node_config_manifest(skill_node_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Subset of skill config for experiment_manifest.json."""
    if not skill_node_config:
        return {}
    return {
        "use_skill_node": skill_node_config.get("use_skill_node"),
        "skill_injection_mode": skill_node_config.get("skill_injection_mode"),
        "original_skill_node_path": skill_node_config.get("original_skill_node_path"),
        "resolved_skill_node_path": skill_node_config.get("resolved_skill_node_path"),
        "fallback_used": skill_node_config.get("fallback_used"),
        "skill_retrieval_threshold": skill_node_config.get("skill_retrieval_threshold"),
        "skill_retrieval_top_k": skill_node_config.get("skill_retrieval_top_k"),
        "skill_graph_mode": skill_node_config.get("skill_graph_mode"),
        "build_skill_edges": skill_node_config.get("build_skill_edges"),
        "skill_edge_confidence_threshold": skill_node_config.get(
            "skill_edge_confidence_threshold"
        ),
        "use_skill_edges": skill_node_config.get("use_skill_edges"),
        "skill_edge_expansion_hops": skill_node_config.get("skill_edge_expansion_hops"),
        "skill_edge_max_expanded": skill_node_config.get("skill_edge_max_expanded"),
        "extraction_skill_graph_path": skill_node_config.get("extraction_skill_graph_path"),
        "skill_graph_domain_id": skill_node_config.get("skill_graph_domain_id"),
        "skill_graph_domain": skill_node_config.get("skill_graph_domain"),
    }


def build_experiment_manifest(
    log_dir: str,
    variant: Dict[str, Any],
    episodes: List[Dict[str, Any]],
    skill_node_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    manifest = {
        "log_dir": log_dir,
        "variant": variant,
        "experiment_files": EXPERIMENT_FILES,
        "episode_artifact_template": EPISODE_FILES,
        "llm_components": LLM_COMPONENTS,
        "episodes": episodes,
    }
    cfg = build_skill_node_config_manifest(skill_node_config)
    if cfg:
        manifest["skill_node_config"] = cfg
    return manifest
