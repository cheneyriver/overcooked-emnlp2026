import time
import datetime
import os
import json
from argparse import ArgumentParser
import numpy as np
from rich import print as rprint

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  
os.environ["CUDA_VISIBLE_DEVICES"] = "-1" 
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*cuBLAS factory.*") # ignore "Unable to register cuBLAS factory" due to use tf-CPU


from distutils.util import strtobool
def boolean_argument(value):
    """Convert a string value to boolean."""
    return bool(strtobool(value))

# import pkg_resources
# VERSION = pkg_resources.get_distribution("overcooked_ai").version
import importlib_metadata
VERSION = importlib_metadata.version("overcooked_ai")
print(f'\n----This overcook version is {VERSION}----\n')

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.agents.agent import AgentGroup
from overcooked_ai_py.mdp.actions import Action


from utils import NEW_LAYOUTS, OLD_LAYOUTS, make_agent
from episode_logging.episode_recorder import EpisodeRecorder, write_experiment_manifest
from episode_logging.manifest import episode_file_names
from skill_graph.pipeline import skill_graph_path, update_experiment_skill_graph
from skill_graph.skill_edge_builder import build_skill_edges
from skill_graph.export_skill_graph_timeline import (
    export_skill_graph_timeline,
    save_episode_graph_snapshot,
)
from skill_graph.skill_path import build_skill_node_config, resolve_skill_node_path
def print_experiment_mode(variant, p0_algo, p1_algo, layout: str):
    """One-line summary of engineering mode (prompt level, skill graph, lite mode)."""
    skill_on = bool(variant.get("use_skill_node")) or bool(variant.get("skill_graph"))
    dual = p0_algo == "ProAgent" and p1_algo == "ProAgent"
    use_layout = bool(variant.get("use_layout_functions")) and dual
    lite_on = bool(variant.get("lite_scoring"))
    parts = [
        f"prompt={variant.get('prompt_level')}",
        f"belief_revision={variant.get('belief_revision')}",
        f"skill_graph={'on' if skill_on else 'OFF'}",
        f"skill_inject={variant.get('skill_injection_mode', 'none')}",
        f"layout_functions={'on' if use_layout else 'OFF'}",
        f"lite_scoring={'on' if lite_on else 'OFF'}",
    ]
    if lite_on and skill_on:
        parts.append("lite+skill_graph=both_on")
    print("[Experiment] " + " | ".join(parts))


def resolve_log_dir(variant, layout, horizon, p0_algo, p1_algo, num_episodes):
    """Determine experiment log directory once at startup (shared by results + episode traces)."""
    if variant.get("log_dir"):
        log_dir = variant["log_dir"]
    elif variant.get("debug"):
        timestamp = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        log_dir = (
            f"experiments/{timestamp}_{layout}_{horizon}_"
            f"{p0_algo}_{p1_algo}_{num_episodes}numep"
        )
    else:
        log_dir = None
    if log_dir and not os.path.exists(log_dir):
        os.makedirs(log_dir)
    return log_dir


def main(variant):

    layout = variant['layout']
    horizon = variant['horizon']
    episode = variant['episode']


    mode = variant['mode']
    
    if VERSION == '1.1.0':
        mdp = OvercookedGridworld.from_layout_name(NEW_LAYOUTS[layout])
    elif VERSION == '0.0.1':
        mdp = OvercookedGridworld.from_layout_name(OLD_LAYOUTS[layout])

    env = OvercookedEnv(mdp, horizon=horizon)
    env.reset()

    
    p0_algo = variant['p0']
    p1_algo = variant['p1']
    dual_proagent = p0_algo == "ProAgent" and p1_algo == "ProAgent"
    use_layout_functions = (
        bool(variant.get("use_layout_functions", True))
        and dual_proagent
    )
    print(f"\n===P0 agent: {p0_algo} | P1 agent: {p1_algo}===\n")
    print_experiment_mode(variant, p0_algo, p1_algo, layout)
    if variant.get("belief_revision") and variant.get("prompt_level") != "l3-aip":
        print(
            "[Warning] belief_revision only affects Planner when --prompt_level l3-aip "
            f"(current: {variant.get('prompt_level')})"
        )

    gpt_model = variant.get('gpt_model')
    prompt_level = variant.get('prompt_level')
    retrival_method = variant.get('retrival_method')
    K = variant.get('K')

    # Shared log dir for results_*.json and per-episode Skill Graph evidence files
    log_dir = None
    recorder = None
    if variant.get('save'):
        log_dir = resolve_log_dir(variant, layout, horizon, p0_algo, p1_algo, episode)
        if log_dir:
            recorder = EpisodeRecorder(log_dir)
            print(f"[EpisodeRecorder] logging to {log_dir}")

    skill_node_config = build_skill_node_config(
        variant, log_dir, layout=layout, p0_algo=p0_algo, p1_algo=p1_algo,
    )
    if (
        skill_node_config.get("use_skill_node")
        or variant.get("skill_graph")
        or variant.get("build_skill_edges", False)
    ):
        print(
            f"[SkillGraph] extract={bool(variant.get('skill_graph'))} "
            f"mode={variant.get('skill_extraction_mode', 'llm')} | "
            f"edges={bool(variant.get('build_skill_edges', False))} | "
            f"inject={bool(skill_node_config.get('use_skill_node'))} "
            f"use_edges={bool(skill_node_config.get('use_skill_edges'))} "
            f"domain={skill_node_config.get('skill_graph_domain_id')} "
            f"graph_mode={skill_node_config.get('skill_graph_mode')} "
            f"path={skill_node_config.get('resolved_skill_node_path')} "
            f"threshold={skill_node_config.get('skill_retrieval_threshold')}"
        )

    start_time = time.time()
    results = []
    episode_manifest_records = []

    for ep_idx in range(episode):

        episode_path_resolution = resolve_skill_node_path(
            variant.get("skill_node_path"),
            log_dir,
            bool(variant.get("use_skill_node")),
            layout=layout,
            p0_algo=p0_algo,
            p1_algo=p1_algo,
            variant=variant,
        )

        lite_dual_proagent = (
            bool(variant.get("lite_scoring"))
            and p0_algo == "ProAgent"
            and p1_algo == "ProAgent"
        )
        agents_list = []
        for player_idx, alg in enumerate([p0_algo, p1_algo]):
            if alg == "ProAgent":
                assert variant['gpt_model'] is not None, "you should choose a gpt model"
                print(f"\n----Use {variant['gpt_model']}----\n")
                agent = make_agent(
                    alg, mdp, layout, model=variant['gpt_model'],
                    prompt_level=variant['prompt_level'],
                    belief_revision=variant['belief_revision'],
                    retrival_method=variant['retrival_method'], K=variant['K'],
                    api_sleep=variant['api_sleep'],
                    api_error_sleep=variant['api_error_sleep'],
                    agent_index=player_idx,
                    use_layout_functions=use_layout_functions,
                    use_skill_node=variant.get('use_skill_node', False),
                    skill_node_path=episode_path_resolution.get("resolved_skill_node_path"),
                    skill_retrieval_top_k=variant.get('skill_retrieval_top_k', 1),
                    skill_retrieval_threshold=variant.get('skill_retrieval_threshold', 0.5),
                    skill_injection_mode=variant.get('skill_injection_mode', 'none'),
                    use_skill_edges=variant.get('use_skill_edges', False),
                    skill_edge_expansion_hops=variant.get('skill_edge_expansion_hops', 1),
                    skill_edge_max_expanded=variant.get('skill_edge_max_expanded', 4),
                    p0_algo=p0_algo,
                    p1_algo=p1_algo,
                    skill_log_dir=log_dir,
                    skill_path_resolution=episode_path_resolution,
                    skill_graph_mode=skill_node_config.get("skill_graph_mode"),
                    planner_io_print=bool(variant.get("planner_io", True)),
                    lite_scoring=bool(variant.get("lite_scoring", False)),
                    auto_unstuck=lite_dual_proagent,
                    lite_planner_io_print=bool(
                        variant.get("lite_scoring", False)
                        and variant.get("lite_planner_io", True)
                    ),
                    use_entropy_comm=bool(variant.get("use_entropy_comm", False)),
                    entropy_comm_low_threshold=variant.get(
                        "entropy_comm_low_threshold", 0.35
                    ),
                    entropy_comm_high_threshold=variant.get(
                        "entropy_comm_high_threshold", 0.65
                    ),
                    entropy_comm_ws=variant.get("entropy_comm_ws", 0.45),
                    entropy_comm_wg=variant.get("entropy_comm_wg", 0.25),
                    entropy_comm_wc=variant.get("entropy_comm_wc", 0.30),
                    entropy_comm_log_debug=bool(
                        variant.get("entropy_comm_log_debug", True)
                    ),
                    entropy_comm_cold_start_intent=bool(
                        variant.get("entropy_comm_cold_start_intent", True)
                    ),
                    entropy_comm_high_mode_requires_coop=bool(
                        variant.get("entropy_comm_high_mode_requires_coop", True)
                    ),
                    entropy_comm_coop_gate=variant.get("entropy_comm_coop_gate", 0.45),
                    entropy_comm_cold_start_coop_gate=variant.get(
                        "entropy_comm_cold_start_coop_gate", 0.65
                    ),
                    entropy_comm_use_layout_templates=bool(
                        variant.get("entropy_comm_use_layout_templates", True)
                    ),
                    entropy_comm_use_delta_reception=bool(
                        variant.get("entropy_comm_use_delta_reception", True)
                    ),
                    entropy_comm_reception_delta_threshold=variant.get(
                        "entropy_comm_reception_delta_threshold", 0.05
                    ),
                    entropy_comm_contract_ttl_steps=int(
                        variant.get("entropy_comm_contract_ttl_steps", 8)
                    ),
                )
                if use_layout_functions:
                    print(f"[LayoutFunction] P{player_idx} map={layout}")
            elif alg == "BC":
                agent = make_agent(alg, mdp, layout, seed_id=ep_idx)
            else:
                agent = make_agent(alg, mdp, layout)
            agents_list.append(agent)

        if lite_dual_proagent:
            from proagent.lite_coordination import LiteCoordinationBoard

            lite_board = LiteCoordinationBoard()
            for agent in agents_list:
                if hasattr(agent, "set_lite_coordination_board"):
                    agent.set_lite_coordination_board(lite_board)
            print(
                "[LiteScoring] Shared planner coordination board attached (P0 plans first). "
                "auto_unstuck=True for both agents."
            )
            if variant.get("use_entropy_comm"):
                print(
                    "[EntropyComm] enabled for lite dual-ProAgent "
                    f"(thresholds={variant.get('entropy_comm_low_threshold')}/"
                    f"{variant.get('entropy_comm_high_threshold')})."
                )

        team = AgentGroup(*agents_list)
        team.reset()

        if variant.get("use_skill_node", False):
            for agent in team.agents:
                if hasattr(agent, "configure_skill_node_loading"):
                    agent.configure_skill_node_loading(
                        episode_path_resolution,
                        episode_id=ep_idx,
                        skill_graph_mode=skill_node_config.get("skill_graph_mode"),
                    )

        env.reset()
        r_total = 0
        episode_done = False

        skill_load_info = None
        for agent in team.agents:
            if hasattr(agent, "loaded_skill_nodes_count"):
                skill_load_info = {
                    "episode_id": ep_idx,
                    "resolved_skill_node_path": getattr(agent, "skill_node_path", None),
                    "loaded_skill_nodes_count": agent.loaded_skill_nodes_count,
                    "loaded_skill_edges_count": getattr(agent, "loaded_skill_edges_count", 0),
                    "skill_graph_mode": getattr(agent, "skill_graph_mode", None),
                    "path_resolution": getattr(agent, "skill_path_resolution", None),
                }
                break

        if recorder is not None:
            recorder.start_episode(
                episode_id=ep_idx,
                layout=layout,
                horizon=horizon,
                p0_algo=p0_algo,
                p1_algo=p1_algo,
                variant=variant,
                mdp=env.mdp,
                skill_load_info=skill_load_info,
            )

        if mode == 'exp':
            for t in range(horizon):
                s_t = env.state
                # print(s_t.timestep, env.t)
                print(f'\n>>>>>>>>>>>>>time: {t}<<<<<<<<<<<<<<<<<<<<<\n')
                print(env.mdp.state_string(s_t).replace('ø', 'o'))   

                a_t = team.joint_action(s_t) 
                print(f"\n-----------Controller-----------\n")    
                print(f"action: P0 {Action.to_char(a_t[0])} | P1 {Action.to_char(a_t[1])}")

                obs, reward, done, env_info = env.step(a_t)

                if recorder is not None:
                    recorder.record_step(
                        t=t,
                        state=s_t,
                        joint_action=a_t,
                        next_state=obs,
                        reward=reward,
                        done=done,
                        env_info=env_info,
                        agents=team.agents,
                        env=env,
                    )

                ml_actions = obs.ml_actions
                skills = f""
                for pi, ml_action in enumerate(ml_actions):
                    if ml_action == None:
                        continue
                    skills += f"P{pi} finished <{ml_action}>. "
                print(skills)

                r_total += reward
                rprint("[red]" + f'r: {reward} | total: {r_total}\n\n')

                episode_done = done
                if done:
                    break

            ## finish one episode
            if p0_algo == "ProAgent"  or p1_algo == "ProAgent":
                print(f"\n================\n")
                try: # ProAgent id = 0
                    print(f"P1's real behavior: {team.agents[0].teammate_ml_actions_dict}")
                    print(f"The infered P1's intention: {team.agents[0].teammate_intentions_dict}")
                except: # ProAgent id = 1
                    print(f"P0's real behavior: {team.agents[1].teammate_ml_actions_dict}")
                    print(f"The infered P0's intention: {team.agents[1].teammate_intentions_dict}")
                print(f"\n================\n")

            
        elif mode == 'demo':
            pass

        # Snapshot ProAgent dialog / dicts before next episode's team.reset()
        if recorder is not None:
            recorder.finish_episode(
                total_reward=r_total,
                agents=team.agents,
                env=env,
            )
            summary_path, trace_path = recorder.save_episode()
            if variant.get("skill_graph") and summary_path:
                result, nodes_path, graph_path, extraction_record = update_experiment_skill_graph(
                    log_dir=log_dir,
                    summary_path=summary_path,
                    raw_trace_path=trace_path,
                    layout=layout,
                    p0_algo=p0_algo,
                    p1_algo=p1_algo,
                    variant=variant,
                    extraction_mode=variant.get("skill_extraction_mode", "llm"),
                    gpt_model=variant.get("gpt_model", "gpt-3.5-turbo"),
                    api_sleep=variant.get("api_sleep", 1.0),
                    api_error_sleep=variant.get("api_error_sleep", 5.0),
                )
                recorder.attach_skill_graph_extraction(extraction_record)
                recorder.save_summary_after_skill_graph()
                n_nodes = len(result.get("skill_nodes") or [])
                n_segments = len(result.get("candidate_segments") or [])
                print(
                    f"[SkillGraph] episode {ep_idx}: {n_segments} segments, "
                    f"{n_nodes} nodes -> {nodes_path}; merged -> {graph_path}"
                )
            if variant.get("skill_graph") and log_dir:
                merged_graph_path = skill_graph_path(
                    log_dir,
                    layout=layout,
                    p0_algo=p0_algo,
                    p1_algo=p1_algo,
                    variant=variant,
                )
                if variant.get("build_skill_edges", False) and os.path.isfile(
                    merged_graph_path
                ):
                    try:
                        edge_summary = build_skill_edges(
                            merged_graph_path,
                            use_llm=True,
                            confidence_threshold=variant.get(
                                "skill_edge_confidence_threshold", 0.6
                            ),
                            max_candidate_pairs=variant.get("skill_edge_max_candidate_pairs"),
                            gpt_model=variant.get("gpt_model", "gpt-3.5-turbo"),
                            api_sleep=variant.get("api_sleep", 1.0),
                            api_error_sleep=variant.get("api_error_sleep", 5.0),
                        )
                        print(
                            f"[SkillGraph] episode {ep_idx}: edges "
                            f"{edge_summary.get('num_edges_saved')} saved "
                            f"(+{edge_summary.get('num_edges_created')} new, "
                            f"candidates={edge_summary.get('num_candidate_pairs')})"
                        )
                    except Exception as exc:
                        print(
                            f"[SkillGraph] episode {ep_idx}: edge build failed: {exc}"
                        )
                if os.path.isfile(merged_graph_path):
                    snap_path = save_episode_graph_snapshot(
                        log_dir,
                        ep_idx,
                        merged_graph_path,
                        total_reward=r_total,
                    )
                    print(
                        f"[SkillGraph] episode {ep_idx}: graph snapshot -> {snap_path}"
                    )
            ep_files = episode_file_names(ep_idx)
            ep_record = {
                "episode_id": ep_idx,
                "total_reward": r_total,
                "files": {k: os.path.join(log_dir, v) for k, v in ep_files.items()},
            }
            if skill_load_info:
                ep_record["skill_load"] = skill_load_info
            episode_manifest_records.append(ep_record)

        print(f"Episode {ep_idx+1}/{episode}: {r_total}\n====\n\n")
        results.append(r_total)

        
   
    end_time = time.time()
    print(f"Cost time : {end_time - start_time:.3f}s-----\n\n")



    result_dict = {
        "input": variant,
        "raw_results": results,
        "mean_result": int(np.mean(results)),
    }
    for (k,v) in result_dict.items():
        print(f'{k}: {v}')

    if variant['save']:
        if log_dir is None:
            log_dir = resolve_log_dir(variant, layout, horizon, p0_algo, p1_algo, episode)

        print(f"This is {log_dir}")
        if p0_algo == "ProAgent"  or p1_algo == "ProAgent":
            json_file = f"{log_dir}/results_{episode}_{horizon}_{gpt_model}_{prompt_level}_{retrival_method}_{K}.json"
        else:
            json_file = f"{log_dir}/results_{episode}_{horizon}.json"
        with open(json_file, "w") as f:
            json.dump(result_dict, f, indent=4)

        if log_dir and episode_manifest_records:
            write_experiment_manifest(
                log_dir, variant, episode_manifest_records,
                skill_node_config=skill_node_config,
            )
        if variant.get("skill_graph") and log_dir:
            try:
                merged_path, compact_path = export_skill_graph_timeline(
                    log_dir,
                    layout=layout,
                    p0_algo=p0_algo,
                    p1_algo=p1_algo,
                    variant=variant,
                )
                print(
                    f"[SkillGraphTimeline] merged timeline -> {merged_path}\n"
                    f"[SkillGraphTimeline] compact summary -> {compact_path}"
                )
            except Exception as exc:
                print(f"[SkillGraphTimeline] export failed: {exc}")


    
if __name__ == '__main__':

    '''
    python main.py --layout cramped_room --p0 Greedy --p1 Greedy --horizon 100
    python main.py --layout cramped_room --p0 ProAgent --p1 BC --horizon 400 -pl l2-ap
    '''
    parser = ArgumentParser(description='OvercookedAI Experiment')

    # these are basis parses
    parser.add_argument('--layout', '-l', type=str, default='cramped_room', choices=['cramped_room', 'asymmetric_advantages', 'coordination_ring', 'forced_coordination', 'counter_circuit'])
    parser.add_argument('--p0',  type=str, default='Greedy', choices=['ProAgent', 'Greedy', 'COLE', 'FCP', 'MEP', 'PBT', 'SP', 'BC', 'Random', 'Stay', 'Human'], help='Algorithm for P0 agent 0')
    parser.add_argument('--p1', type=str, default='Greedy', choices=['ProAgent', 'Greedy', 'COLE', 'FCP', 'MEP', 'PBT', 'SP', 'BC', 'Random', 'Stay', 'Human'], help='Algorithm for P1 agent 1')
    parser.add_argument('--horizon', type=int, default=400, help='Horizon steps in one game')
    parser.add_argument('--episode', type=int, default=1, help='Number of episodes')

    # these parsers are only required when using ProAgent.
    parser.add_argument('--gpt_model', type=str, default='gpt-3.5-turbo', choices=['text-davinci-003', 'gpt-3.5-turbo-16k', 'gpt-3.5-turbo-0301', 'gpt-3.5-turbo', 'gpt-4', 'gpt-4-0314', 'gpt-4o-mini', 'gpt-5.1'], help='GPT model for ProAgent (default: gpt-3.5-turbo)')
    parser.add_argument('--prompt_level', '-pl', type=str, default='l2-ap', choices=['l1-p', 'l2-ap', 'l3-aip'], help="'l1-p': direct plan; 'l2-ap': analysis + plan (default); 'l3-aip': + teammate intention inference")
    parser.add_argument('--belief_revision', '-br', type=boolean_argument, default=False, help='Guess teammate intention each step (requires l3-aip; default: off)')
    parser.add_argument('--planner_io', type=boolean_argument, default=True, help='Print structured Planner input/output each GPT call (default: on)')
    parser.add_argument(
        '--use_layout_functions',
        type=boolean_argument,
        default=True,
        help='Dual ProAgent: inject per-layout player responsibilities into Planner prompt (default: on)',
    )
    parser.add_argument('--retrival_method', type=str, default="recent_k", choices=['recent_k', 'bert_topk'], help='Use similarity-based(BERT, CLIP) retrieval or retrieve recent K history in dialog.')
    parser.add_argument('--K', type=int, default=1, help="The number of dialogues you want to retrieve.")
    parser.add_argument('--api_sleep', type=float, default=1.0,
                        help='Seconds to wait after each successful GPT call (legacy was 10; use 0 to disable)')
    parser.add_argument('--api_error_sleep', type=float, default=5.0,
                        help='Seconds to wait after a failed GPT call before retry (429/rate-limit uses at least 10)')

    # 
    parser.add_argument('--mode', type=str, default='exp', choices=['exp', 'demo'], help='exp mode run step-by-step, demo mode run via traj')                                
    parser.add_argument('--save', type=boolean_argument, default=True, help='Whether save the result')
    parser.add_argument('--log_dir', type=str, default=None, help='dir to save result')
    parser.add_argument(
        '--skill_graph_domains_root',
        type=str,
        default=None,
        help=(
            'Root for per-domain skill_graph.json (default: '
            'experiments/skill_graph_domains). When running from src/, use e.g. '
            '../test_entropy/skill_graph_domains to keep graphs next to src/.'
        ),
    )
    parser.add_argument('--debug', type=boolean_argument, default=True, help='debug mode')
    parser.add_argument(
        '--skill_graph',
        type=boolean_argument,
        default=False,
        help='After each episode, extract skill nodes (default: off for engineering runs)',
    )
    parser.add_argument(
        '--use_skill_node',
        type=boolean_argument,
        default=False,
        help='Inject skill nodes into Planner prompt (default: off)',
    )
    parser.add_argument(
        '--skill_node_path',
        type=str,
        default=None,
        help='Override skill_graph.json path (default: log_dir/skill_graph.json)',
    )
    parser.add_argument('--skill_retrieval_top_k', type=int, default=1,
                        help='Max skill nodes injected per Planner step (default: 1)')
    parser.add_argument('--skill_retrieval_threshold', type=float, default=0.5,
                        help='Min similarity to inject; below threshold skips injection (default: 0.5)')
    parser.add_argument(
        '--skill_injection_mode',
        type=str,
        default='none',
        choices=['none', 'content_only', 'content_code_hint', 'random_node', 'graph_context'],
        help='Skill injection mode (default: none)',
    )
    parser.add_argument(
        '--use_skill_edges',
        type=boolean_argument,
        default=False,
        help='Use skill graph edges for online retrieval (default: off)',
    )
    parser.add_argument(
        '--skill_edge_expansion_hops',
        type=int,
        default=1,
        help='Edge hops for graph-aware retrieval (default: 1)',
    )
    parser.add_argument(
        '--skill_edge_max_expanded',
        type=int,
        default=4,
        help='Max nodes injected in graph_context mode (default: 4)',
    )
    parser.add_argument(
        '--skill_extraction_mode',
        type=str,
        default='llm',
        choices=['llm', 'rule_based'],
        help='How to build skill nodes after each episode: llm (default) or rule_based ablation',
    )
    parser.add_argument(
        '--build_skill_edges',
        type=boolean_argument,
        default=False,
        help='After each episode, build/merge edges in skill_graph.json (default: off)',
    )
    parser.add_argument(
        '--skill_edge_confidence_threshold',
        type=float,
        default=0.6,
        help='Min confidence to save an edge when build_skill_edges is on (default: 0.6)',
    )
    parser.add_argument(
        '--skill_edge_max_candidate_pairs',
        type=int,
        default=None,
        help='Cap node pairs sent to edge LLM per episode (default: no cap)',
    )
    parser.add_argument(
        '--lite_scoring',
        type=boolean_argument,
        default=False,
        help=(
            'Lite engineering mode for dual ProAgent stability: minimal '
            'prompt + lite_correct_action only. Forces off skill_graph, '
            'use_skill_node, team_coordination, planner_feedback, belief '
            'revision, planner_io and verbose Explainer recovery.'
        ),
    )
    parser.add_argument(
        '--lite_planner_io',
        type=boolean_argument,
        default=True,
        help=(
            'With --lite_scoring: print each P0/P1 lite Planner call to terminal '
            '(prompt, teammate plan from board, GPT raw, final MLA). Default: on.'
        ),
    )
    parser.add_argument(
        '--use_entropy_comm',
        type=boolean_argument,
        default=False,
        help=(
            'Lite dual-ProAgent only: entropy-driven adaptive communication via '
            'LiteCoordinationBoard (default: off).'
        ),
    )
    parser.add_argument(
        '--entropy_comm_low_threshold',
        type=float,
        default=0.35,
        help='H_comm below this -> minimal communication mode (default: 0.35)',
    )
    parser.add_argument(
        '--entropy_comm_high_threshold',
        type=float,
        default=0.65,
        help='H_comm below this -> intent_broadcast; else coordination_request (default: 0.65)',
    )
    parser.add_argument(
        '--entropy_comm_ws',
        type=float,
        default=0.45,
        help='Weight for H_skill in H_comm (default: 0.45)',
    )
    parser.add_argument(
        '--entropy_comm_wg',
        type=float,
        default=0.25,
        help='Weight for H_graph in H_comm (default: 0.25)',
    )
    parser.add_argument(
        '--entropy_comm_wc',
        type=float,
        default=0.30,
        help='Weight for H_coop in H_comm (default: 0.30)',
    )
    parser.add_argument(
        '--entropy_comm_log_debug',
        type=boolean_argument,
        default=True,
        help='Write experiments/<log_dir>/entropy_comm_debug.jsonl (default: on)',
    )
    parser.add_argument(
        '--entropy_comm_cold_start_intent',
        type=boolean_argument,
        default=True,
        help='Cold start (no skill graph yet): default intent_broadcast unless critical coop conflict (default: on)',
    )
    parser.add_argument(
        '--entropy_comm_high_mode_requires_coop',
        type=boolean_argument,
        default=True,
        help='High H_comm only becomes coordination_request when H_coop or critical conflict (default: on)',
    )
    parser.add_argument(
        '--entropy_comm_coop_gate',
        type=float,
        default=0.45,
        help='Min H_coop to allow coordination_request when H_comm is high (default: 0.45)',
    )
    parser.add_argument(
        '--entropy_comm_cold_start_coop_gate',
        type=float,
        default=0.65,
        help='Min H_coop for coordination_request during skill_graph_not_found_yet (default: 0.65)',
    )
    parser.add_argument(
        '--entropy_comm_use_layout_templates',
        type=boolean_argument,
        default=True,
        help='Use layout-specific cooperation message templates (default: on)',
    )
    parser.add_argument(
        '--entropy_comm_use_delta_reception',
        type=boolean_argument,
        default=True,
        help='Adopt partner messages only when estimated ΔH_comm is negative (default: on)',
    )
    parser.add_argument(
        '--entropy_comm_reception_delta_threshold',
        type=float,
        default=0.05,
        help='Min |ΔH_comm| drop required to adopt partner message (default: 0.05)',
    )
    parser.add_argument(
        '--entropy_comm_contract_ttl_steps',
        type=int,
        default=8,
        help='Max age (timesteps) of partner comm for coordination contract (default: 8)',
    )


    args = parser.parse_args()
    variant = vars(args)
    if variant.get("lite_scoring"):
        # Lite mode: minimal planner prompt + optional lite_correct_action only.
        # Skill Graph / belief / research planner_io remain independently configurable.
        variant["belief_revision"] = False
        variant["planner_io"] = False
        if not variant.get("use_skill_node") and not variant.get("skill_graph"):
            variant["use_skill_node"] = False
        if not variant.get("skill_injection_mode") or variant.get("skill_injection_mode") == "none":
            variant["skill_injection_mode"] = "none"
        if variant.get("use_skill_node") and variant.get("skill_injection_mode") == "none":
            variant["skill_injection_mode"] = "graph_context"
        print(
            "[LiteScoring] enabled (belief_revision and planner_io off by default). "
            "Post-episode skill_graph extraction and online skill injection (--use_skill_node) "
            "both work with lite mode when enabled."
        )


    start_time = time.time()
    main(variant)
    end_time = time.time()
    print(f"\n=======Finshed all=========\n")
    print(f"Cost time : {end_time - start_time:.3f}s-----\n\n")
