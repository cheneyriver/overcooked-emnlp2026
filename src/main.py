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
from skill_graph.skill_path import build_skill_node_config, resolve_skill_node_path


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
    print(f"\n===P0 agent: {p0_algo} | P1 agent: {p1_algo}===\n")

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
        or variant.get("build_skill_edges", True)
    ):
        print(
            f"[SkillGraph] extract={bool(variant.get('skill_graph'))} "
            f"mode={variant.get('skill_extraction_mode', 'llm')} | "
            f"edges={bool(variant.get('build_skill_edges', True))} | "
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

        agents_list = []
        for alg in [p0_algo, p1_algo]:
            if alg == "ProAgent":
                assert variant['gpt_model']!=None, print(f'you should choose a gpt model')
                print(f"\n----Use {variant['gpt_model']}----\n")
                gpt_model = variant['gpt_model']
                retrival_method = variant['retrival_method']
                K = variant['K']
                prompt_level = variant['prompt_level']
                belief_revision = variant['belief_revision']
                agent = make_agent(alg, mdp, layout, model=gpt_model, 
                                   prompt_level=prompt_level, 
                                   belief_revision=belief_revision, 
                                   retrival_method=retrival_method, K=K,
                                   api_sleep=variant['api_sleep'],
                                   api_error_sleep=variant['api_error_sleep'],
                                   use_skill_node=variant.get('use_skill_node', True),
                                   skill_node_path=episode_path_resolution.get("resolved_skill_node_path"),
                                   skill_retrieval_top_k=variant.get('skill_retrieval_top_k', 1),
                                   skill_retrieval_threshold=variant.get('skill_retrieval_threshold', 0.5),
                                   skill_injection_mode=variant.get('skill_injection_mode', 'graph_context'),
                                   use_skill_edges=variant.get('use_skill_edges', True),
                                   skill_edge_expansion_hops=variant.get('skill_edge_expansion_hops', 1),
                                   skill_edge_max_expanded=variant.get('skill_edge_max_expanded', 4),
                                   p0_algo=p0_algo,
                                   p1_algo=p1_algo,
                                   skill_log_dir=log_dir,
                                   skill_path_resolution=episode_path_resolution,
                                   skill_graph_mode=skill_node_config.get("skill_graph_mode"))
            elif alg == "BC":
                agent = make_agent(alg, mdp, layout, seed_id=ep_idx)
            else:
                agent = make_agent(alg, mdp, layout)
            agents_list.append(agent)

        team = AgentGroup(*agents_list)
        team.reset()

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
            if (
                log_dir
                and variant.get("build_skill_edges", True)
            ):
                merged_graph_path = skill_graph_path(
                    log_dir,
                    layout=layout,
                    p0_algo=p0_algo,
                    p1_algo=p1_algo,
                    variant=variant,
                )
                if os.path.isfile(merged_graph_path):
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
    parser.add_argument('--prompt_level', '-pl', type=str, default='l2-ap', choices=['l1-p', 'l2-ap', 'l3-aip'], help="'l1-p': make plans directly without CoT; 'l2-ap': plans with analysis; 'l3-aip': plans with analysis and intention.")
    parser.add_argument('--belief_revision', '-br', type=boolean_argument, default=False, help='whether we use belief_revision or not')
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
    parser.add_argument('--debug', type=boolean_argument, default=True, help='debug mode')
    parser.add_argument(
        '--skill_graph',
        type=boolean_argument,
        default=True,
        help='After each episode, extract skill nodes into log_dir/skill_graph.json (default: on)',
    )
    parser.add_argument(
        '--use_skill_node',
        type=boolean_argument,
        default=True,
        help='Retrieve skill nodes and inject into Planner prompt (default: on; use False to ablate)',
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
        default='graph_context',
        choices=['none', 'content_only', 'content_code_hint', 'random_node', 'graph_context'],
        help='Skill injection mode (default: graph_context = online graph-aware sections)',
    )
    parser.add_argument(
        '--use_skill_edges',
        type=boolean_argument,
        default=True,
        help='Use skill graph edges for online retrieval (default: on; online graph grows each episode)',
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
        default=True,
        help='After each episode, build/merge edges in skill_graph.json (default: on; False to ablate)',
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


    args = parser.parse_args()
    variant = vars(args)


    start_time = time.time()
    main(variant)
    end_time = time.time()
    print(f"\n=======Finshed all=========\n")
    print(f"Cost time : {end_time - start_time:.3f}s-----\n\n")
