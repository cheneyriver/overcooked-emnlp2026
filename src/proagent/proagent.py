import itertools, os, json, re
from collections import defaultdict
import numpy as np
import pkg_resources
import sys 
import copy 
from .modules import Module
from overcooked_ai_py.mdp.actions import Action, Direction
from overcooked_ai_py.planning.search import find_path 
from overcooked_ai_py.planning.search import get_intersect_counter 
from overcooked_ai_py.planning.search import query_counter_states 

# Resolve paths from src/ (not process cwd) so keys load when run from repo root.
_src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
openai_key_file = os.path.join(_src_dir, "openai_key.txt")
openai_base_file = os.path.join(_src_dir, "openai_api_base.txt")
PROMPT_DIR = os.path.join(_src_dir, "prompts")

NAME_TO_ACTION = {
	"NORTH": Direction.NORTH,
	"SOUTH": Direction.SOUTH,
	"EAST": Direction.EAST,
	"WEST": Direction.WEST,
	"INTERACT": Action.INTERACT,
	"STAY": Action.STAY
}


class ProAgent(object):
	"""
	This agent uses GPT-3.5 to generate actions.
	"""
	def __init__(self, model="gpt-5.1"):
		self.agent_index = None
		self.model = model

		self.openai_api_keys = []
		self.load_openai_keys()
		self.openai_api_base = None
		self.load_openai_api_base()
		self.key_rotation = True

	def load_openai_keys(self):
		with open(openai_key_file, "r") as f:
			context = f.read()
		self.openai_api_keys = [
			line.strip() for line in context.splitlines() if line.strip()
		]
		if not self.openai_api_keys:
			raise ValueError(
				f"No API key found in {openai_key_file}. "
				"Put one key per line with no blank lines."
			)

	def load_openai_api_base(self):
		if os.path.exists(openai_base_file):
			with open(openai_base_file, "r") as f:
				self.openai_api_base = f.read().strip()
		else:
			self.openai_api_base = None

	def openai_api_key(self):
		if self.key_rotation:
			self.update_openai_key()
		key = self.openai_api_keys[0]
		if not key:
			raise ValueError(f"Empty API key in {openai_key_file}")
		return key

	def update_openai_key(self):
		self.openai_api_keys.append(self.openai_api_keys.pop(0))

	def openai_api_base_url(self):
		return self.openai_api_base

	def set_agent_index(self, agent_index):
		raise NotImplementedError

	def action(self, state):
		raise NotImplementedError

	def reset(self):
		raise NotImplementedError


class ProMediumLevelAgent(ProAgent):
	"""
	This agent default to use GPT-3.5 to generate medium level actions.
	"""
	def __init__(
			self,
			mlam,
			layout,
			model='gpt-5.1',
			prompt_level='l2-ap', # ['l1-p', 'l2-ap', 'l3-aip']
			belief_revision=False,
			retrival_method="recent_k",
			K=1,
			api_sleep=1.0,
			api_error_sleep=5.0,
			auto_unstuck=False,
			controller_mode='new', # the default overcooked-ai Greedy controller
			debug_mode='N', 
			agent_index=None,
			outdir = None,
			# Skill node retrieval / Planner injection (default off)
			use_skill_node=False,
			skill_node_path=None,
			skill_retrieval_top_k=1,
			skill_retrieval_threshold=0.5,
			skill_injection_mode="graph_context",
			p0_algo=None,
			p1_algo=None,
			skill_log_dir=None,
			skill_path_resolution=None,
			skill_graph_mode=None,
			use_skill_edges=True,
			skill_edge_expansion_hops=1,
			skill_edge_max_expanded=4,
			use_layout_functions=False,
			planner_io_print=True,
			lite_scoring=False,
			lite_planner_io_print=False,
			use_entropy_comm=False,
			entropy_comm_low_threshold=0.35,
			entropy_comm_high_threshold=0.65,
			entropy_comm_ws=0.45,
			entropy_comm_wg=0.25,
			entropy_comm_wc=0.30,
			entropy_comm_log_debug=True,
			entropy_comm_cold_start_intent=True,
			entropy_comm_high_mode_requires_coop=True,
			entropy_comm_coop_gate=0.45,
			entropy_comm_cold_start_coop_gate=0.65,
			entropy_comm_use_layout_templates=True,
			entropy_comm_use_delta_reception=True,
			entropy_comm_reception_delta_threshold=0.05,
			entropy_comm_contract_ttl_steps=8,
		):
		super().__init__(model=model)

		self.trace = True 
		self.debug_mode = 'Y' 
		self.controller_mode = controller_mode 
		self.mlam = mlam
		self.layout = layout
		self.mdp = self.mlam.mdp
		
		self.out_dir = outdir 
		self.agent_index = agent_index
		self.use_layout_functions = bool(use_layout_functions)
		self.lite_scoring = bool(lite_scoring)
		if self.lite_scoring:
			# Lite mode: never enable belief revision (research-only path).
			self.belief_revision = False
		self.planner_io_print = bool(planner_io_print) and not self.lite_scoring
		self.lite_planner_io_print = bool(lite_planner_io_print) and self.lite_scoring
		self._counter_has_onion = None
		self._counter_has_dish = None
		self._counter_dish_count = None
		self._lite_coord_board = None
		self._lite_fc_help_attempts = 0
		self._lite_fc_help_sent = False
		self.planner_prompt_path = None

		self.prompt_level = prompt_level
		self.belief_revision = belief_revision

		self.retrival_method = retrival_method
		self.K = K
		self.api_sleep = api_sleep
		self.api_error_sleep = api_error_sleep

		self.use_skill_node = bool(use_skill_node)
		self.skill_node_path = skill_node_path
		self.skill_log_dir = skill_log_dir
		self.skill_path_resolution = skill_path_resolution or {}
		self.skill_graph_mode = skill_graph_mode or "disabled"
		self.skill_retrieval_top_k = int(skill_retrieval_top_k)
		self.skill_retrieval_threshold = float(skill_retrieval_threshold)
		self.skill_injection_mode = skill_injection_mode or "content_code_hint"
		self.use_skill_edges = bool(use_skill_edges)
		self.skill_edge_expansion_hops = int(skill_edge_expansion_hops)
		self.skill_edge_max_expanded = int(skill_edge_max_expanded)
		_p0 = p0_algo or "unknown"
		_p1 = p1_algo or "unknown"
		self.skill_agent_pair = f"{_p0}-{_p1}"
		self._skill_graph_cache = {"nodes": [], "edges": [], "episodes": []}
		self._skill_nodes_cache = []
		self.loaded_skill_nodes_count = 0
		self.loaded_skill_edges_count = 0
		self._skill_last_delivery_timestep = None
		self._skill_last_failure_reason = None
		self._skill_episode_id = None
		if self.use_skill_node:
			self._reload_skill_nodes()
		
		self.prev_state = None
		self.auto_unstuck = auto_unstuck

		self.current_ml_action = None
		self.current_ml_action_steps = 0
		self.lite_stuck_timeout_steps = 10
		self._lite_stuck_hint = None
		self.time_to_wait = 0
		self.possible_motion_goals = None
		self.pot_id_to_pos = []
		self._last_skill_retrieval = {}
		self._last_skill_retrieval_log = None
		self._last_skill_current_context = None

		self.use_entropy_comm = bool(use_entropy_comm)
		self.entropy_comm_low_threshold = float(entropy_comm_low_threshold)
		self.entropy_comm_high_threshold = float(entropy_comm_high_threshold)
		self.entropy_comm_ws = float(entropy_comm_ws)
		self.entropy_comm_wg = float(entropy_comm_wg)
		self.entropy_comm_wc = float(entropy_comm_wc)
		self.entropy_comm_log_debug = bool(entropy_comm_log_debug)
		self.entropy_comm_cold_start_intent = bool(entropy_comm_cold_start_intent)
		self.entropy_comm_high_mode_requires_coop = bool(entropy_comm_high_mode_requires_coop)
		self.entropy_comm_coop_gate = float(entropy_comm_coop_gate)
		self.entropy_comm_cold_start_coop_gate = float(entropy_comm_cold_start_coop_gate)
		self.entropy_comm_use_layout_templates = bool(entropy_comm_use_layout_templates)
		self.entropy_comm_use_delta_reception = bool(entropy_comm_use_delta_reception)
		self.entropy_comm_reception_delta_threshold = float(
			entropy_comm_reception_delta_threshold
		)
		self.entropy_comm_contract_ttl_steps = int(entropy_comm_contract_ttl_steps)
		self._entropy_comm_debug_path = None

		# Per-episode logs for Skill Graph evidence export (see episode_logging/episode_recorder.py)
		self.episode_llm_log = []
		self.episode_decision_log = []
		self.episode_controller_log = []
		self.episode_belief_log = []
		self.episode_entropy_comm_trace = []

		self.layout_prompt = self.generate_layout_prompt()

	def configure_skill_node_loading(self, path_resolution, episode_id=None, skill_graph_mode=None):
		"""Re-resolve path and reload nodes at episode start (online accumulation)."""
		self.skill_path_resolution = path_resolution or {}
		self.skill_node_path = self.skill_path_resolution.get("resolved_skill_node_path")
		if skill_graph_mode is not None:
			self.skill_graph_mode = skill_graph_mode
		self._skill_episode_id = episode_id
		if self.use_skill_node:
			self._reload_skill_nodes()

	def _reload_skill_nodes(self):
		from skill_graph.skill_path import resolve_skill_node_path
		from skill_graph.skill_retriever import load_skill_graph_from_path

		if not self.use_skill_node:
			self._skill_graph_cache = {"nodes": [], "edges": [], "episodes": []}
			self._skill_nodes_cache = []
			self.loaded_skill_nodes_count = 0
			self.loaded_skill_edges_count = 0
			return

		if self.skill_path_resolution:
			resolution = self.skill_path_resolution
		else:
			resolution = resolve_skill_node_path(
				self.skill_node_path,
				self.skill_log_dir,
				True,
			)
			self.skill_path_resolution = resolution
			self.skill_node_path = resolution.get("resolved_skill_node_path")

		path = resolution.get("resolved_skill_node_path")
		if path and os.path.isfile(path):
			try:
				self._skill_graph_cache = load_skill_graph_from_path(path)
			except Exception:
				self._skill_graph_cache = {"nodes": [], "edges": [], "episodes": []}
		else:
			self._skill_graph_cache = {"nodes": [], "edges": [], "episodes": []}
		self._skill_nodes_cache = list(self._skill_graph_cache.get("nodes") or [])
		self.loaded_skill_nodes_count = len(self._skill_nodes_cache)
		self.loaded_skill_edges_count = len(self._skill_graph_cache.get("edges") or [])

		ep = self._skill_episode_id
		ep_tag = f"episode {ep}" if ep is not None else "episode ?"
		print(
			f"[SkillNode] {ep_tag} reload: path={path!r} "
			f"exists={resolution.get('path_exists')} "
			f"loaded={self.loaded_skill_nodes_count} edges={self.loaded_skill_edges_count} "
			f"fallback={resolution.get('fallback_used')} "
			f"reason={resolution.get('reason')} "
			f"mode={self.skill_graph_mode} use_edges={self.use_skill_edges}"
		)


	def set_mdp(self, mdp):
		self.mdp = mdp

	def create_gptmodule(self, module_name, file_type='txt', retrival_method='recent_k', K=10):
		print(f"\n--->Initializing GPT {module_name}<---\n")    

		# prompt_file = os.path.join(PROMPT_DIR, self.model, module_name, self.layout+f'_{self.agent_index}.'+file_type)

		if "gpt" in self.model or "text-davinci" in self.model:
			model_name = "gpt"
		elif "claude" in self.model:
			model_name = "claude"
	
		if module_name == "planner":
			prompt_file = os.path.join(PROMPT_DIR, model_name, module_name, self.prompt_level, f'{self.layout}_{self.agent_index}.{file_type}')
			if not os.path.exists(prompt_file) and self.prompt_level != "l2-ap":
				fallback = os.path.join(PROMPT_DIR, model_name, module_name, "l2-ap", f'{self.layout}_{self.agent_index}.{file_type}')
				if os.path.exists(fallback):
					print(f"[ProAgent] planner prompt missing: {prompt_file}")
					print(f"[ProAgent] falling back to: {fallback}")
					prompt_file = fallback
		elif module_name == "explainer":
			prompt_file = os.path.join(PROMPT_DIR, model_name, module_name, f'player{self.agent_index}.{file_type}')
		else:
			raise Exception(f"Module {module_name} not supported.")

		if not os.path.exists(prompt_file):
			raise FileNotFoundError(
				f"Planner prompt not found: {prompt_file}. "
				f"For dual ProAgent use --prompt_level l2-ap, or add prompts under prompts/gpt/planner/{self.prompt_level}/."
			)

		if module_name == "planner":
			self.planner_prompt_path = prompt_file

		with open(prompt_file, "r") as f:
			if file_type == 'json':
				messages = json.load(f)
			elif file_type == 'txt':
				messages = [{"role": "system", "content": f.read()}]
			else:
				print("Unsupported file format.")
		
		return Module(
			messages,
			self.model,
			retrival_method,
			K,
			api_sleep=self.api_sleep,
			api_error_sleep=self.api_error_sleep,
		)

	def reset(self):
		self.planner.reset()
		self.explainer.reset()
		self.prev_state = None
		self.current_ml_action = None
		self.current_ml_action_steps = 0
		self._lite_stuck_hint = None
		self.time_to_wait = 0
		self.possible_motion_goals = None
		self.current_timestep = 0
		self.teammate_ml_actions_dict = {}
		self.teammate_intentions_dict = {}
		self._lite_fc_help_attempts = 0
		self._lite_fc_help_sent = False
		self.episode_llm_log = []
		self.episode_decision_log = []
		self.episode_controller_log = []
		self.episode_belief_log = []
		self.episode_entropy_comm_trace = []
		self._skill_last_delivery_timestep = None
		self._skill_last_failure_reason = None
		self._last_skill_retrieval = {}
		self._last_skill_retrieval_log = None
		self._last_skill_current_context = None

	def belief_revision_active(self):
		return self.prompt_level == "l3-aip" and bool(self.belief_revision)

	def _append_belief_log(self, timestep, event, extra=None):
		"""Record belief / intention-tracking state (active only under l3-aip + -br true)."""
		if not self.belief_revision_active() and event in (
			"intention_inferred",
			"belief_mismatch_observed",
		):
			return
		entry = {
			"timestep": timestep,
			"event": event,
			"belief_revision_active": self.belief_revision_active(),
			"prompt_level": self.prompt_level,
			"belief_revision_flag": bool(self.belief_revision),
			"teammate_real_behavior": dict(self.teammate_ml_actions_dict),
			"teammate_inferred_intention": dict(self.teammate_intentions_dict),
		}
		if extra:
			entry.update(extra)
		self.episode_belief_log.append(entry)

	def _append_llm_log(
		self,
		module_name,
		component_role,
		timestep,
		input_payload,
		output_payload,
		extra=None,
	):
		entry = {
			"timestep": timestep,
			"module": module_name,
			"component_role": component_role,
			"model": self.model,
			"prompt_level": self.prompt_level,
			"retrieval_method": self.retrival_method,
			"retrieval_k": self.K,
			"input": input_payload,
			"output": output_payload,
		}
		if extra:
			entry.update(extra)
		self.episode_llm_log.append(entry)

	def _motion_goal_to_str(self, goal):
		if goal is None:
			return None
		try:
			return str(goal)
		except Exception:
			return repr(goal)

	def set_agent_index(self, agent_index):
		self.agent_index = agent_index
		self.planner = self.create_gptmodule("planner", retrival_method=self.retrival_method, K=self.K)
		self.explainer = self.create_gptmodule("explainer", retrival_method='recent_k', K=self.K)

		print(
			f"[Planner] P{self.agent_index} system prompt file: {self.planner_prompt_path}"
		)
		if self.lite_scoring: 
			# Replace the verbose research-mode system prompt with a tiny one;
			# all binding rules are embedded in the per-call lite user prompt.
			self.planner.instruction_head_list = [{
				"role": "system",
				"content": (
					"You are a lite Overcooked middle-level planner. "
					"Each request gives you the current scene and binding priority "
					"rules. Output EXACTLY one MLA, formatted as "
					"'Plan for Player N: \"<mla>\"' on a single line. "
					"Never include analysis, JSON, or extra text."
				),
			}]
			self.planner.dialog_history_list = []
			print(f"[LiteScoring] P{self.agent_index} planner system prompt overridden (minimal).")

	def _print_planner_io(
		self,
		ts,
		*,
		role_prompt,
		belief_prompt,
		state_only_prompt,
		skill_suffix,
		combined_user_prompt,
		messages_sent,
		raw_response,
		ml_action,
	):
		"""Structured Planner I/O for prompt tuning (terminal)."""
		if not self.planner_io_print:
			return
		bar = "=" * 76
		print(f"\n{bar}")
		print(
			f"[Planner I/O] player={self.agent_index} scene={ts} "
			f"prompt_level={self.prompt_level} "
			f"belief={'on' if self.belief_revision_active() else 'off'}"
		)
		print(f"system_prompt_file: {self.planner_prompt_path}")
		print(bar)
		print("\n--- (A) SYSTEM (fixed rules + examples; edit the file above) ---\n")
		if messages_sent:
			sys_msg = next((m for m in messages_sent if m.get("role") == "system"), None)
			if sys_msg:
				content = sys_msg.get("content") or ""
				if len(content) > 2400:
					print(content[:2400])
					print(f"\n... [system truncated, {len(content)} chars total; see file] ...\n")
				else:
					print(content)
		print("\n--- (B) USER message parts (dynamic; appended each GPT call) ---\n")
		if role_prompt:
			print("[B1 layout_function]\n", role_prompt.strip(), sep="")
		else:
			print("[B1 layout_function] (none)")
		if belief_prompt:
			print("\n[B2 belief / teammate intention]\n", belief_prompt.strip(), sep="")
		else:
			print("\n[B2 belief] (disabled — l2-ap or -br false)")
		print("\n[B3 state_scene]\n", (state_only_prompt or "").strip(), sep="")
		if skill_suffix:
			print("\n[B4 skill_injection]\n", skill_suffix.strip(), sep="")
		print("\n--- (C) FULL user message sent to API (B1+B2+B3+B4) ---\n")
		print(combined_user_prompt)
		if messages_sent and len(messages_sent) > 2:
			print(
				f"\n--- (D) dialog cache: {len(messages_sent) - 2} prior user/assistant turn(s) before (C) ---"
			)
			for m in messages_sent[1:-1]:
				role = m.get("role", "?")
				body = (m.get("content") or "")[:400]
				print(f"  [{role}] {body}{'...' if len(m.get('content') or '') > 400 else ''}")
		print(f"\n{bar}")
		print("--- (E) GPT raw response ---\n")
		print(raw_response)
		print(f"\n--- (F) Parser -> env executes this ---\n")
		print(f"executor_ml_action: {ml_action}")
		print(f"{bar}\n")

	def _print_lite_planner_io(
		self,
		ts,
		*,
		prompt: str,
		partner_plan,
		partner_block: str,
		raw_response: str,
		proposed: str,
		final_str: str,
		correction_reason,
		legal_retry_raw_response=None,
		legal_retry_proposed=None,
		retry_raw_response=None,
		retry_proposed=None,
		retry_correction_reason=None,
		coord_reason=None,
		source: str = "lite_generate_ml_action",
		skill_retrieval_log=None,
	):
		"""Terminal trace for dual-ProAgent lite Planner (P0 then P1 per scene)."""
		if not self.lite_planner_io_print:
			return
		bar = "=" * 78
		print(f"\n{bar}")
		print(
			f"[LitePlanner] scene={ts} player=P{self.agent_index} "
			f"source={source} skill_injection="
			f"{'on' if self.use_skill_node else 'off'}"
		)
		if skill_retrieval_log:
			injected = skill_retrieval_log.get("injected")
			node_id = skill_retrieval_log.get("retrieved_node_id")
			print(
				f"--- Skill retrieval --- injected={injected} "
				f"node_id={node_id} reason={skill_retrieval_log.get('reason')}"
			)
		if partner_plan:
			print(
				f"--- Teammate plan on board (P{1 - self.agent_index}) ---\n"
				f"  action: {partner_plan.get('final_action')}\n"
				f"  held:   {partner_plan.get('self_held')}"
			)
		elif partner_block.strip():
			print("--- Teammate plan on board ---\n" + partner_block.strip())
		else:
			print("--- Teammate plan on board --- (none; P0 has not published this scene yet)")
		print(f"\n--- User prompt ({len(prompt)} chars) ---\n{prompt}")
		print(f"\n--- GPT raw ---\n{raw_response}")
		if legal_retry_raw_response:
			print(f"\n--- GPT legal retry ---\n{legal_retry_raw_response}")
		if retry_raw_response:
			print(f"\n--- GPT post-correct retry ---\n{retry_raw_response}")
		print("\n--- MLA pipeline ---")
		print(f"  proposed:           {proposed}")
		if legal_retry_proposed is not None:
			print(f"  legal_retry:        {legal_retry_proposed}")
		if retry_proposed is not None:
			print(f"  post_correct_retry: {retry_proposed}")
		if correction_reason:
			print(f"  after lite_correct: ({correction_reason})")
		if retry_correction_reason:
			print(f"  after retry:        ({retry_correction_reason})")
		if coord_reason:
			print(f"  after coord_yield:  ({coord_reason})")
		print(f"  final (published):  {final_str}")
		print(f"{bar}\n")

	def generate_layout_prompt(self):
		layout_prompt_dict = {
			"onion_dispenser": " <Onion Dispenser {id}>",
			"dish_dispenser": " <Dish Dispenser {id}>",
			"tomato_dispenser": " <Tomato Dispenser {id}>",
			"serving": " <Serving Loc {id}>",
			"pot": " <Pot {id}>",
		}
		layout_prompt = "Here's the layout of the kitchen:"
		for obj_type, prompt_template in layout_prompt_dict.items():
			locations = getattr(self.mdp, f"get_{obj_type}_locations")()
			for obj_id, obj_pos in enumerate(locations):
				layout_prompt += prompt_template.format(id=obj_id) + ","
				if obj_type == "pot":
					self.pot_id_to_pos.append(obj_pos)
		layout_prompt = layout_prompt[:-1] + ".\n"
		return layout_prompt
	  
	def generate_state_prompt(self, state):
		ego = state.players[self.agent_index]
		teammate = state.players[1 - self.agent_index]

		time_prompt = f"Scene {state.timestep}: "
		ego_object = ego.held_object.name if ego.held_object else "nothing"
		teammate_object = teammate.held_object.name if teammate.held_object else "nothing"
		ego_state_prompt = f"<Player {self.agent_index}> holds "
		if ego_object == 'soup':
			ego_state_prompt += f"a dish with {ego_object} and needs to deliver soup.  "
		elif ego_object == 'nothing':
			ego_state_prompt += f"{ego_object}. "
		else:
			ego_state_prompt += f"one {ego_object}. "
		
		teammate_state_prompt = f"<Player {1-self.agent_index}> holds "
		if teammate_object == 'soup':
			teammate_state_prompt += f"a dish with {teammate_object}. "
		elif teammate_object == "nothing":
			teammate_state_prompt += f"{teammate_object}. "
		else:
			teammate_state_prompt += f"one {teammate_object}. "

		
		kitchen_state_prompt = "Kitchen states: "
		prompt_dict = {
			"empty": "<Pot {id}> is empty; ",
			"cooking": "<Pot {id}> starts cooking, the soup will be ready after {t} timesteps; ",
			"ready": "<Pot {id}> has already cooked the soup; ",
			"1_items": "<Pot {id}> has 1 onion; ",
			"2_items": "<Pot {id}> has 2 onions; ",
			"3_items": "<Pot {id}> has 3 onions and is full; "
		}

		pot_states_dict = self.mdp.get_pot_states(state)   

		if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
			for key in pot_states_dict.keys():
				if key == "cooking":
					for pos in pot_states_dict[key]:
						pot_id = self.pot_id_to_pos.index(pos)
						soup_object = state.get_object(pos)
						kitchen_state_prompt += prompt_dict[key].format(id=pot_id, t=soup_object.cook_time_remaining)
				else:
					for pos in pot_states_dict[key]:
						pot_id = self.pot_id_to_pos.index(pos)
						kitchen_state_prompt += prompt_dict[key].format(id=pot_id) 
		
		elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
			for key in pot_states_dict.keys():
				if key == "empty":
					for pos in pot_states_dict[key]: 
						pot_id = self.pot_id_to_pos.index(pos)
						kitchen_state_prompt += prompt_dict[key].format(id=pot_id)     
				else: # key = 'onion' or 'tomota'
					for soup_key in pot_states_dict[key].keys():
						# soup_key: ready, cooking, partially_full
						for pos in pot_states_dict[key][soup_key]:
							pot_id = self.pot_id_to_pos.index(pos)
							soup_object = state.get_object(pos)
							soup_type, num_items, cook_time = soup_object.state
							if soup_key == "cooking":
								kitchen_state_prompt += prompt_dict[soup_key].format(id=pot_id, t=self.mdp.soup_cooking_time-cook_time)
							elif soup_key == "partially_full":
								pass
							else:
								kitchen_state_prompt += prompt_dict[soup_key].format(id=pot_id)
 

		intersect_counters = get_intersect_counter(
								state.players_pos_and_or[self.agent_index], 
								state.players_pos_and_or[1 - self.agent_index], 
								self.mdp, 
								self.mlam
							)
		counter_states = query_counter_states(self.mdp, state)  

		if self.layout == 'forced_coordination': 
			kitchen_state_prompt += '{} counters can be visited by <Player {}>. Their states are as follows: '.format(len(intersect_counters), self.agent_index)
			count_states = {}  
			for i in intersect_counters:  
				obj_i = 'nothing' 
				if counter_states[i] != ' ': 
					obj_i = counter_states[i]                
				if obj_i in count_states:  
					count_states[obj_i] += 1
				else: 
					count_states[obj_i]  = 1 
			total_obj = ['onion', 'dish']
			for i in count_states:   
				if i == 'nothing': 
					continue 
				kitchen_state_prompt += f'{count_states[i]} counters have {i}. '   
			for i in total_obj: 
				if i not in count_states:        
					kitchen_state_prompt += f'No counters have {i}. ' 

		return (self.layout_prompt + time_prompt + ego_state_prompt +
				teammate_state_prompt + kitchen_state_prompt)

	def generate_belief_prompt(self):
		ego_id = self.agent_index
		other_id = 1 - ego_id
		intention_prompt = (
			f"<Player {ego_id}> inferred intentions for <Player {other_id}> "
			f"(by scene): {self.teammate_intentions_dict}.\n"
		)
		real_behavior_prompt = (
			f"<Player {other_id}> completed MLAs (observed): {self.teammate_ml_actions_dict}.\n"
		)
		return intention_prompt + real_behavior_prompt
	
	##################
	'''
	The followings are the Planner part
	'''
	##################

	def action(self, state):

		start_pos_and_or = state.players_pos_and_or[self.agent_index]

		# only use to record the teammate ml_action, 
		# if teammate finish ml_action in t-1, it will record in s_t, 
		# otherwise, s_t will just record None,
		# and we here check this information and store it into proagent
		self.current_timestep = state.timestep
		self._update_counter_supply(state)
		if state.ml_actions[1-self.agent_index] != None:
			observed = state.ml_actions[1-self.agent_index]
			ts_key = str(self.current_timestep - 1)
			self.teammate_ml_actions_dict[ts_key] = observed
			inferred = self.teammate_intentions_dict.get(ts_key)
			if inferred is not None and str(inferred) != str(observed):
				self._append_belief_log(
					self.current_timestep,
					"belief_mismatch_observed",
					extra={
						"observation_timestep": ts_key,
						"observed_behavior": observed,
						"inferred_intention": inferred,
					},
				)

		if self.lite_scoring:
			self._lite_maybe_abort_stuck_mla(state)

		# if current ml action does not exist, generate a new one
		if self.current_ml_action is None:
			self.current_ml_action = self.generate_ml_action(state)

		# if the current ml action is in process, Player{self.agent_index} done, else generate a new one
		if self.current_ml_action_steps > 0:
			current_ml_action_done = self.check_current_ml_action_done(state)
			if current_ml_action_done:
				# generate a new ml action
				self.generate_success_feedback(state)
				self.current_ml_action = self.generate_ml_action(state)

		if self.lite_scoring:
			# Lite mode: skip Explainer loop. At most ONE local correction;
			# anything still invalid falls through to wait(1).
			if not self.validate_current_ml_action(state):
				self.episode_decision_log.append({
					"timestep": self.current_timestep,
					"event": "lite_validation_failed",
					"failed_skill": self.current_ml_action,
				})
				self.current_ml_action = self._lite_replan_after_invalid(state)
				if not self.validate_current_ml_action(state):
					self.current_ml_action = "wait(1)"
					self._sync_wait_timer(self.current_ml_action)
					self.episode_decision_log.append({
						"timestep": self.current_timestep,
						"event": "lite_validation_gave_up",
						"fallback_ml_action": "wait(1)",
					})
		else:
			count = 0
			while not self.validate_current_ml_action(state):
				self._skill_last_failure_reason = "validation_failed_pending"
				self.episode_decision_log.append({
					"timestep": self.current_timestep,
					"event": "validation_failed",
					"failed_skill": self.current_ml_action,
					"retry_count": count,
				})
				self.trace = False
				self.generate_failure_feedback(state)
				self.current_ml_action = self.generate_ml_action(state)

				count += 1
				if count > 3:
					self.current_ml_action = "wait(1)"
					self._sync_wait_timer(self.current_ml_action)
					self.episode_decision_log.append({
						"timestep": self.current_timestep,
						"event": "validation_gave_up",
						"fallback_ml_action": self.current_ml_action,
						"retry_count": count,
					})

		
		self.trace = True 
		current_motion_goal = None
		if "wait" in self.current_ml_action:
			if self.time_to_wait <= 0:
				self._sync_wait_timer(self.current_ml_action)
			self.current_ml_action_steps += 1
			self.time_to_wait -= 1
			current_motion_goal = None
			if self._lite_wait_should_approach_cooking_pot(state):
				possible_motion_goals = self._lite_motion_goals_wait_near_pot(state)
			else:
				possible_motion_goals = self.find_motion_goals(state)
			if possible_motion_goals:
				current_motion_goal, chosen_action = self.choose_motion_goal(
					start_pos_and_or,
					possible_motion_goals,
					state,
				)
			else:
				chosen_action = Action.STAY
			if chosen_action is None:
				chosen_action = Action.STAY
			if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
				self.prev_state = state
				return chosen_action, {}
			elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
				self.prev_state = state
				return chosen_action
		else:
			possible_motion_goals = self.find_motion_goals(state)    
			current_motion_goal, chosen_action = self.choose_motion_goal(
				start_pos_and_or, 
				possible_motion_goals, 
				state
			)
		# if "wait" in self.current_ml_action: 
		# 	print(f'current motion goal for P{self.agent_index} is wait') 
		# else: 
		# 	if current_motion_goal is None: 
		# 		current_motion_goal = 'None' 
		# 	print(f'current motion goal for P{self.agent_index} is {current_motion_goal}') 


		if self.auto_unstuck and chosen_action != Action.INTERACT:
			if (
					self.prev_state is not None
					and state.players
					== self.prev_state.players
			):
				if self.agent_index == 0:
					joint_actions = list(
						itertools.product(Action.ALL_ACTIONS, [Action.STAY])
					)
				elif self.agent_index == 1:
					joint_actions = list(
						itertools.product([Action.STAY], Action.ALL_ACTIONS)
					)
				else:
					raise ValueError("Player index not recognized")

				unblocking_joint_actions = []
				for j_a in joint_actions:
					if j_a != [Action.INTERACT,Action.STAY] and  j_a != [Action.STAY,Action.INTERACT]:
						if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
							new_state, _ = self.mlam.mdp.get_state_transition(state, j_a)
						elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
							new_state, _, _ = self.mlam.mdp.get_state_transition(state, j_a)		
						if (
								new_state.players_pos_and_or
								!= self.prev_state.players_pos_and_or
							):
							unblocking_joint_actions.append(j_a)
				unblocking_joint_actions.append([Action.STAY, Action.STAY])
				chosen_action = unblocking_joint_actions[
					np.random.choice(len(unblocking_joint_actions))
				][self.agent_index]

		self.prev_state = state
		if chosen_action is None:
			# No motion goal could be planned for current MLA; fall back to wait.
			self.current_ml_action = "wait(1)"
			self._sync_wait_timer(self.current_ml_action)
			chosen_action = Action.STAY
			self.episode_decision_log.append({
				"timestep": self.current_timestep,
				"event": "no_motion_goal_fallback",
				"fallback_ml_action": self.current_ml_action,
			})
		self.current_ml_action_steps += 1

		self.episode_controller_log.append({
			"timestep": self.current_timestep,
			"component": "controller",
			"current_ml_action": self.current_ml_action,
			"ml_action_steps": self.current_ml_action_steps,
			"motion_goal": self._motion_goal_to_str(current_motion_goal),
			"low_level_action": Action.to_char(chosen_action),
			"auto_unstuck": bool(self.auto_unstuck),
		})

		# print(f'ml_action = {self.current_ml_action}') 
		# print(f'P{self.agent_index} : {Action.to_char(chosen_action)}')
		if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
			return chosen_action, {}
		elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
			return chosen_action

	def parse_ml_action(self, response, agent_index): 

		if agent_index == 0: 
			pattern = r'layer\s*0: (.+)'
		elif agent_index == 1: 
			pattern = r'layer\s*1: (.+)'
		else:
			raise ValueError("Unsupported agent index.")

		match = re.search(pattern, response)
		if match:
			action_string = match.group(1)
		else:
			# raise Exception("please check the query")
			action_string = response
			# print("please check the query")

		# Parse the response to get the medium level action string
		try: 
			ml_action = action_string.split()[0]
		except: 
			print('failed on 528') 
			action_string = 'wait(1)'
			ml_action = action_string
			# ml_action = 'wait(1)' 

		if "place" in action_string:
			ml_action = "place_obj_on_counter"
		elif "pick" in action_string:
			if "onion" in action_string:
				ml_action = "pickup_onion"
			elif "tomato" in action_string:
				ml_action = "pickup_tomato"
			elif "dish" in action_string:
				ml_action = "pickup_dish"
		elif "put" in action_string:
			if "onion" in action_string:
				ml_action = "put_onion_in_pot"
			elif "tomato" in action_string:
				ml_action = "put_tomato_in_pot"
		elif "fill" in action_string:   
			ml_action = "fill_dish_with_soup"
		elif "deliver" in action_string:
			ml_action = "deliver_soup"
		elif "wait" not in action_string:
			ml_action='wait(1)'  
			action_string = ml_action
		if "wait" in action_string:
			self._sync_wait_timer(action_string)
			ml_action = f"wait({self.time_to_wait})"

		else:
			pass
		
		# aviod to generate two skill, eg, Plan for Player 0: "deliver_soup(), pickup(onion)".
		if "," in ml_action:
			ml_action = ml_action.split(',')[0].strip()

		            
		return ml_action    


	def generate_ml_action(self, state):
		"""
		Selects a medium level action for the current state.
		Motion goals can be thought of instructions of the form:
			[do X] at location [Y]

		In this method, X (e.g. deliver the soup, pick up an onion, etc) is chosen based on
		a simple set of  heuristics based on the current state.

		Effectively, will return a list of all possible locations Y in which the selected
		medium level action X can be performed.
		"""
		if self.lite_scoring:
			return self._lite_generate_ml_action(state)
		ts = getattr(state, "timestep", self.current_timestep)
		belief_prompt = self.generate_belief_prompt() if self.belief_revision_active() else ""
		state_only_prompt = self.generate_state_prompt(state)
		skill_suffix, skill_retrieval_log = self._build_skill_memory_injection(state)
		self._last_skill_retrieval = skill_retrieval_log or {}

		role_prompt = ""
		if self.use_layout_functions and self.layout:
			from proagent.layout_player_functions import format_layout_function_prompt

			role_prompt = format_layout_function_prompt(
				self.layout, self.agent_index if self.agent_index is not None else 0
			)

		state_prompt = role_prompt + belief_prompt + state_only_prompt + skill_suffix
		self._append_belief_log(
			ts,
			"planner_observation",
			extra={
				"belief_prompt": belief_prompt,
				"role_prompt": role_prompt,
				"use_layout_functions": self.use_layout_functions,
				"layout": self.layout,
				"state_prompt": state_only_prompt,
				"skill_retrieval": skill_retrieval_log,
				"combined_observation_prompt": state_prompt,
			},
		)

		state_message = {"role": "user", "content": state_prompt}
		self.planner.current_user_message = state_message
		# Do not pass stop='Scene' to the API: ChatAnywhere returns 503 with stop
		# sequences on gpt-5.x. Truncate locally instead (same intent as original).
		response = self.planner.query(
			key=self.openai_api_key(),
			api_base=self.openai_api_base_url(),
			stop=None,
			trace=self.trace,
		)
		if isinstance(response, str) and 'Scene' in response:
			response = response.split('Scene')[0].strip()

		if 'wait' not in response:
			self.planner.add_msg_to_dialog_history(state_message)
			self.planner.add_msg_to_dialog_history({"role": "assistant", "content": response})

		if self.prompt_level == "l3-aip" and self.belief_revision_active():
			generated_intention = self.parse_ml_action(response, 1 - self.agent_index)
			self.teammate_intentions_dict[str(self.current_timestep)] = generated_intention
			self._append_belief_log(
				ts,
				"intention_inferred",
				extra={
					"inferred_intention": generated_intention,
					"target_player": 1 - self.agent_index,
					"planner_raw_response": response,
				},
			)

		ml_action = self.parse_ml_action(response, self.agent_index)
		self._sync_wait_timer(ml_action)
		teammate_intention = (
			self.teammate_intentions_dict.get(str(self.current_timestep))
			if self.belief_revision_active()
			else None
		)

		if "wait" not in ml_action:
			self.planner.add_msg_to_dialog_history({"role": "assistant", "content": ml_action})

		messages_sent = getattr(self.planner, "last_query_messages", None) or []
		self._append_llm_log(
			module_name="planner",
			component_role="Select next middle-level action (MLA) from kitchen observation",
			timestep=ts,
			input_payload={
				"belief_prompt": belief_prompt,
				"state_prompt": state_only_prompt,
				"skill_retrieval": skill_retrieval_log,
				"messages": messages_sent,
				"prompt": state_prompt,
			},
			output_payload={
				"raw_text": response,
				"final_ml_action": ml_action,
				"teammate_intention": teammate_intention,
				"response": response,
			},
			extra={
				"final_ml_action": ml_action,
				"current_ml_action": ml_action,
				"skill_retrieval": skill_retrieval_log,
			},
		)
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "planner_decision",
			"final_ml_action": ml_action,
			"prompt_level": self.prompt_level,
		})

		self._print_planner_io(
			ts,
			role_prompt=role_prompt,
			belief_prompt=belief_prompt,
			state_only_prompt=state_only_prompt,
			skill_suffix=skill_suffix,
			combined_user_prompt=state_prompt,
			messages_sent=messages_sent,
			raw_response=response,
			ml_action=ml_action,
		)

		self.current_ml_action_steps = 0
		return ml_action

	def _parse_wait_duration(self, action_string: str) -> int:
		from proagent.wait_utils import parse_wait_duration

		return parse_wait_duration(action_string)

	def _sync_wait_timer(self, ml_action: str) -> None:
		from proagent.wait_utils import sync_wait_timer

		sync_wait_timer(self, ml_action)

	# ------------------------------------------------------------------
	# Lite scoring mode helpers
	# ------------------------------------------------------------------
	def set_lite_coordination_board(self, board) -> None:
		"""Attach shared lite planner board (dual ProAgent, set from main.py)."""
		self._lite_coord_board = board

	def _entropy_comm_active(self) -> bool:
		return bool(
			self.lite_scoring
			and self.use_entropy_comm
			and self._lite_coord_board is not None
		)

	def _entropy_comm_debug_path(self):
		log_root = self.skill_log_dir or self.out_dir
		if not log_root or not self.entropy_comm_log_debug:
			return None
		return os.path.join(log_root, "entropy_comm_debug.jsonl")

	def _append_entropy_comm_debug(self, record: dict) -> None:
		self.episode_entropy_comm_trace.append(dict(record))
		path = self._entropy_comm_debug_path()
		if not path:
			return
		try:
			parent = os.path.dirname(path)
			if parent:
				os.makedirs(parent, exist_ok=True)
			with open(path, "a", encoding="utf-8") as f:
				f.write(json.dumps(record, ensure_ascii=False) + "\n")
				f.flush()
		except Exception:
			pass

	def _record_entropy_comm_planner_step(
		self,
		*,
		timestep: int,
		skill_retrieval_log: dict,
		entropy_comm_log: dict,
		entropy_info,
		outgoing_comm_pre: dict,
		outgoing_comm_post: dict,
		adoption: dict,
		partner_entropy_comm: dict,
		final_ml_action: str,
	) -> None:
		"""Structured per-planner snapshot for episode_entropy_comm_trace export."""
		if not self._entropy_comm_active():
			return
		try:
			from proagent.lite_entropy_comm import entropy_info_to_dict

			info_dict = (
				entropy_info_to_dict(entropy_info)
				if entropy_info is not None
				else None
			)
			self._append_entropy_comm_debug(
				{
					"episode_id": self._skill_episode_id,
					"timestep": timestep,
					"player_id": self.agent_index,
					"skill_injected": bool((skill_retrieval_log or {}).get("injected")),
					"skill_reason": (skill_retrieval_log or {}).get("reason"),
					"entropy": info_dict,
					"entropy_comm_log": entropy_comm_log,
					"outgoing_pre": outgoing_comm_pre,
					"outgoing_post": outgoing_comm_post,
					"partner_comm": (partner_entropy_comm or {}).get("comm"),
					"partner_entropy": (partner_entropy_comm or {}).get("entropy"),
					"adoption": adoption,
					"final_ml_action": final_ml_action,
				}
			)
		except Exception:
			pass

	def _lite_entropy_comm_pre_planner(
		self,
		state,
		*,
		partner_plan,
		partner_entropy_comm: dict,
		skill_retrieval_log,
	) -> tuple:
		"""Returns (prompt_suffix, entropy_info, outgoing_pre, adoption, log_payload)."""
		from proagent.lite_entropy_comm import (
			build_coordination_contract_guidance,
			build_entropy_comm_log_payload,
			build_outgoing_message,
			compute_entropy_info,
			decide_partner_message_adoption,
			enrich_context_with_counter_supply,
			enrich_context_with_pot_counts,
			entropy_info_to_dict,
			extract_top_skill,
			format_entropy_comm_prompt_block,
		)
		from skill_graph.skill_retriever import (
			build_current_skill_context,
			build_recent_info_from_agent,
		)

		current_context = self._last_skill_current_context
		if not current_context:
			recent_info = build_recent_info_from_agent(self, state)
			current_context = build_current_skill_context(
				state,
				self.agent_index,
				self.layout,
				self.skill_agent_pair,
				mdp=self.mdp,
				recent_info=recent_info,
			)
		current_context = enrich_context_with_counter_supply(
			current_context,
			counter_has_onion=self._counter_has_onion,
			counter_has_dish=self._counter_has_dish,
		)
		from proagent.overcooked_state_adapter import extract_multi_pot_status

		multi_pot = extract_multi_pot_status(state, mdp=self.mdp)
		current_context = enrich_context_with_pot_counts(
			current_context,
			num_ready=multi_pot.num_ready,
			num_cooking=multi_pot.num_cooking,
			num_partial=multi_pot.num_partial,
			num_empty=multi_pot.num_empty,
			num_pots=multi_pot.num_pots,
		)

		partner_comm = (partner_entropy_comm or {}).get("comm")
		entropy_info = compute_entropy_info(
			current_context,
			skill_retrieval_log,
			partner_plan,
			partner_comm,
			ws=self.entropy_comm_ws,
			wg=self.entropy_comm_wg,
			wc=self.entropy_comm_wc,
			low_threshold=self.entropy_comm_low_threshold,
			high_threshold=self.entropy_comm_high_threshold,
			coop_gate=self.entropy_comm_coop_gate,
			cold_start_coop_gate=self.entropy_comm_cold_start_coop_gate,
			cold_start_intent=self.entropy_comm_cold_start_intent,
			high_mode_requires_coop=self.entropy_comm_high_mode_requires_coop,
		)
		top_skill = extract_top_skill(skill_retrieval_log)
		outgoing_pre = build_outgoing_message(
			entropy_info.mode,
			current_context,
			top_skill=top_skill,
			selected_mla=None,
			skill_retrieval_log=skill_retrieval_log,
			use_layout_templates=self.entropy_comm_use_layout_templates,
		)
		adoption = decide_partner_message_adoption(
			partner_comm,
			current_context,
			entropy_info=entropy_info,
			skill_retrieval_log=skill_retrieval_log,
			use_delta_reception=self.entropy_comm_use_delta_reception,
			delta_threshold=self.entropy_comm_reception_delta_threshold,
			ws=self.entropy_comm_ws,
			wg=self.entropy_comm_wg,
			wc=self.entropy_comm_wc,
		)
		ts = getattr(state, "timestep", self.current_timestep)
		contract_guidance = build_coordination_contract_guidance(
			partner_comm=partner_comm,
			partner_adoption=adoption,
			current_context=current_context,
			mode=entropy_info.mode,
			current_timestep=ts,
			contract_ttl_steps=self.entropy_comm_contract_ttl_steps,
		)
		adoption["coordination_contract"] = contract_guidance
		comm_block = format_entropy_comm_prompt_block(
			entropy_info_to_dict(entropy_info),
			outgoing_pre,
			partner_comm,
			adoption,
			layout=self.layout or "",
			contract_guidance=contract_guidance,
			current_context=current_context,
			current_timestep=ts,
			contract_ttl_steps=self.entropy_comm_contract_ttl_steps,
		)
		log_payload = build_entropy_comm_log_payload(
			enabled=True,
			entropy_info=entropy_info,
			outgoing_comm=outgoing_pre,
			partner_comm=partner_comm,
			adoption=adoption,
			coordination_contract=contract_guidance,
		)
		return comm_block, entropy_info, outgoing_pre, adoption, log_payload

	def _update_counter_supply(self, state) -> None:
		"""Refresh self._counter_has_onion / _counter_has_dish each scene (lite mode FC rule)."""
		try:
			from proagent.lite_scoring_controller import compute_counter_supply
			info = compute_counter_supply(state, self.mdp, self.mlam, self.agent_index)
		except Exception:
			info = {"counter_has_onion": None, "counter_has_dish": None}
		self._counter_has_onion = info.get("counter_has_onion")
		self._counter_has_dish = info.get("counter_has_dish")
		self._counter_dish_count = info.get("counter_dish_count")

	_LITE_STUCK_HINT_DEFAULT = (
		"Previous MLA got stuck for too long. "
		"Do not repeat the same stuck action. "
		"If holding dish and soup is not ready, wait or place it down. "
		"If soup is ready and you hold dish, fill. "
		"If holding soup, deliver. "
		"Avoid choosing the same contested action as teammate."
	)

	def _lite_maybe_abort_stuck_mla(self, state) -> bool:
		"""Lite-only: cancel a long-running incomplete MLA and replan (no Explainer)."""
		if not self.lite_scoring or self.current_ml_action is None:
			return False
		if self.current_ml_action_steps < self.lite_stuck_timeout_steps:
			return False
		if self.check_current_ml_action_done(state):
			return False

		from proagent.overcooked_state_adapter import (
			build_joint_state,
			extract_multi_pot_status,
		)

		previous_ml_action = self.current_ml_action
		steps = self.current_ml_action_steps
		joint = build_joint_state(state, self.agent_index, mdp=self.mdp)
		multi_pot = extract_multi_pot_status(state, mdp=self.mdp)
		ts = getattr(state, "timestep", self.current_timestep)
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "lite_stuck_timeout",
			"previous_ml_action": previous_ml_action,
			"current_ml_action_steps": steps,
			"self_held": joint.self_held,
			"partner_held": joint.partner_held,
			"pot_status": {
				"num_ready": multi_pot.num_ready,
				"num_cooking": multi_pot.num_cooking,
				"num_partial": multi_pot.num_partial,
				"num_empty": multi_pot.num_empty,
			},
		})
		self.current_ml_action = None
		self.current_ml_action_steps = 0
		self._lite_stuck_hint = self._LITE_STUCK_HINT_DEFAULT
		self.current_ml_action = self.generate_ml_action(state)
		return True

	def _lite_fc_help_message(self, joint, multi_pot):
		"""Natural-language one-shot request after repeated FC blocked attempts."""
		if (self.layout or "") != "forced_coordination" or self.agent_index != 0:
			self._lite_fc_help_attempts = 0
			self._lite_fc_help_sent = False
			return None
		blocked = (
			joint.self_held == "none"
			and bool(multi_pot and multi_pot.num_ready > 0)
			and self._counter_has_dish is False
		)
		if not blocked:
			self._lite_fc_help_attempts = 0
			self._lite_fc_help_sent = False
			return None
		self._lite_fc_help_attempts += 1
		if self._lite_fc_help_attempts < 3 or self._lite_fc_help_sent:
			return None
		self._lite_fc_help_sent = True
		return (
			"I cannot get a dish from my side right now. "
			"Please pick up a dish and place it on the shared counter."
		)

	def _lite_prompt_with_skill(self, state, base_prompt: str):
		"""Append B4 skill-graph block to a lite scoring user prompt."""
		skill_suffix, skill_log = self._build_skill_memory_injection(state)
		self._last_skill_retrieval = skill_log or {}
		self._last_skill_retrieval_log = skill_log
		if skill_log and skill_log.get("current_context"):
			self._last_skill_current_context = dict(skill_log["current_context"])
		if skill_suffix:
			return base_prompt.rstrip() + skill_suffix, skill_log
		return base_prompt, skill_log

	def _lite_generate_ml_action(self, state):
		"""Lite mode: legal-action prompt + hard-error replan + lite_correct_action."""
		from proagent.lite_coordination import (
			format_partner_message_block,
			format_partner_plan_block,
			resolve_lite_partner_conflict,
		)
		from proagent.lite_scoring_prompt import (
			build_lite_planner_legal_retry,
			build_lite_retry_prompt,
			build_lite_scoring_prompt,
		)
		from proagent.lite_scoring_controller import (
			lite_correct_action,
			lite_explain_hard_illegal,
			lite_is_hard_illegal,
		)
		from proagent.overcooked_action_types import (
			canonicalize_ml_action,
			ml_action_to_executor_string,
		)
		from proagent.overcooked_state_adapter import (
			build_joint_state,
			extract_multi_pot_status,
		)

		ts = getattr(state, "timestep", self.current_timestep)
		joint = build_joint_state(state, self.agent_index, mdp=self.mdp)
		multi_pot = extract_multi_pot_status(state, mdp=self.mdp)
		partner_plan = None
		partner_block = ""
		partner_message_block = ""
		partner_entropy_comm = {}
		if self._lite_coord_board is not None:
			partner_plan = self._lite_coord_board.get_partner_plan(
				ts, self.agent_index
			)
			partner_block = format_partner_plan_block(
				partner_plan, 1 - self.agent_index
			)
			partner_message_block = format_partner_message_block(
				partner_plan, 1 - self.agent_index
			)
			if self._entropy_comm_active():
				partner_entropy_comm = (
					self._lite_coord_board.get_partner_entropy_comm(
						self.agent_index
					)
					or {}
				)
		stuck_hint = self._lite_stuck_hint
		base_prompt = build_lite_scoring_prompt(
			self.layout,
			self.agent_index,
			joint,
			multi_pot,
			counter_has_onion=self._counter_has_onion,
			counter_has_dish=self._counter_has_dish,
			counter_dish_count=self._counter_dish_count,
			timestep=ts,
			partner_plan_block=partner_block,
			partner_message_block=partner_message_block,
			stuck_hint=stuck_hint,
		)
		prompt, skill_retrieval_log = self._lite_prompt_with_skill(state, base_prompt)
		entropy_comm_log = {"enabled": False}
		entropy_info = None
		outgoing_comm_pre = None
		adoption = None
		if self._entropy_comm_active():
			try:
				comm_block, entropy_info, outgoing_comm_pre, adoption, entropy_comm_log = (
					self._lite_entropy_comm_pre_planner(
						state,
						partner_plan=partner_plan,
						partner_entropy_comm=partner_entropy_comm,
						skill_retrieval_log=skill_retrieval_log,
					)
				)
				if comm_block:
					prompt = prompt.rstrip() + "\n\n" + comm_block
			except Exception as exc:
				from proagent.lite_entropy_comm import build_entropy_comm_log_payload

				entropy_comm_log = build_entropy_comm_log_payload(
					enabled=True, error=str(exc)
				)
		elif self.use_entropy_comm:
			entropy_comm_log = {"enabled": False, "reason": "inactive_context"}
		if stuck_hint:
			self._lite_stuck_hint = None
		# Keep planner stateless: no dialog cache pollution in lite mode.
		self.planner.dialog_history_list = []
		self.planner.current_user_message = {"role": "user", "content": prompt}
		response = self.planner.query(
			key=self.openai_api_key(),
			api_base=self.openai_api_base_url(),
			stop=None,
			trace=True,
		)
		if isinstance(response, str) and "Scene" in response:
			response = response.split("Scene")[0].strip()
		parsed_raw = self.parse_ml_action(response, self.agent_index)
		first_proposed = canonicalize_ml_action(parsed_raw)
		proposed = first_proposed
		# Lite scoring: apply layout-aware corrector on all maps (stable delivery chain).
		skip_lite_correct = False
		legal_retry_prompt = None
		legal_retry_response = None
		legal_retry_proposed = None
		if lite_is_hard_illegal(
			first_proposed,
			joint,
			multi_pot,
			self.layout or "",
			self.agent_index,
			counter_has_onion=self._counter_has_onion,
			counter_has_dish=self._counter_has_dish,
			counter_dish_count=self._counter_dish_count,
		):
			legal_retry_prompt = build_lite_planner_legal_retry(
				prompt,
				illegal_action=ml_action_to_executor_string(first_proposed),
				explanation=lite_explain_hard_illegal(
					first_proposed, joint, multi_pot
				),
			)
			self.planner.dialog_history_list = []
			self.planner.current_user_message = {
				"role": "user",
				"content": legal_retry_prompt,
			}
			legal_retry_response = self.planner.query(
				key=self.openai_api_key(),
				api_base=self.openai_api_base_url(),
				stop=None,
				trace=True,
			)
			if isinstance(legal_retry_response, str) and "Scene" in legal_retry_response:
				legal_retry_response = legal_retry_response.split("Scene")[0].strip()
			legal_retry_raw = self.parse_ml_action(
				legal_retry_response, self.agent_index
			)
			legal_retry_proposed = canonicalize_ml_action(legal_retry_raw)
			proposed = legal_retry_proposed
		if skip_lite_correct:
			final, reason = proposed, None
		else:
			final, reason = lite_correct_action(
				proposed,
				joint,
				multi_pot,
				self.layout or "",
				self.agent_index,
				counter_has_onion=self._counter_has_onion,
				counter_has_dish=self._counter_has_dish,
				counter_dish_count=self._counter_dish_count,
			)
		retry_prompt = None
		retry_response = None
		retry_proposed = None
		retry_reason = None
		if (not skip_lite_correct) and reason in ("lite_illegal_fallback", "lite_illegal_fallback_wait"):
			retry_prompt = build_lite_retry_prompt(
				prompt,
				invalid_action=proposed.value,
				correction_reason=reason,
				held_object=joint.self_held,
			)
			self.planner.dialog_history_list = []
			self.planner.current_user_message = {
				"role": "user",
				"content": retry_prompt,
			}
			retry_response = self.planner.query(
				key=self.openai_api_key(),
				api_base=self.openai_api_base_url(),
				stop=None,
				trace=True,
			)
			if isinstance(retry_response, str) and "Scene" in retry_response:
				retry_response = retry_response.split("Scene")[0].strip()
			retry_raw = self.parse_ml_action(retry_response, self.agent_index)
			retry_proposed = canonicalize_ml_action(retry_raw)
			retry_final, retry_reason = lite_correct_action(
				retry_proposed,
				joint,
				multi_pot,
				self.layout or "",
				self.agent_index,
				counter_has_onion=self._counter_has_onion,
				counter_has_dish=self._counter_has_dish,
				counter_dish_count=self._counter_dish_count,
			)
			final = retry_final
			reason = retry_reason or "lite_retry_accepted"
		if (self.layout or "") == "forced_coordination" and not skip_lite_correct:
			from proagent.fc_fast_lane import apply_fc_fast_lane

			final, fast_reason = apply_fc_fast_lane(
				final,
				joint,
				multi_pot,
				self.agent_index,
				counter_has_onion=self._counter_has_onion,
				counter_has_dish=self._counter_has_dish,
				counter_dish_count=self._counter_dish_count,
			)
			if fast_reason:
				reason = fast_reason
		coord_reason = None
		if self._lite_coord_board is not None:
			final, coord_reason = resolve_lite_partner_conflict(
				final,
				partner_plan,
				self.agent_index,
				joint,
				multi_pot,
				layout=self.layout or "",
			)
			if coord_reason:
				reason = coord_reason
		final_str = ml_action_to_executor_string(final)
		teammate_message = self._lite_fc_help_message(joint, multi_pot)
		if self._entropy_comm_active() and entropy_info is not None:
			try:
				from proagent.lite_entropy_comm import (
					build_debug_jsonl_record,
					entropy_info_to_dict,
					preserve_strategy_message_and_attach_mla,
				)

				post_comm = preserve_strategy_message_and_attach_mla(
					pre_comm=outgoing_comm_pre or {},
					selected_mla=final_str,
					current_context=self._last_skill_current_context or {},
				)
				post_comm["timestep"] = ts
				if adoption and adoption.get("adopted"):
					post_comm["adopted_partner_message"] = True
					post_comm["adoption_reason"] = adoption.get("reason") or ""
				self._lite_coord_board.update_entropy_comm(
					self.agent_index,
					entropy_info_to_dict(entropy_info),
					post_comm,
				)
				if entropy_comm_log.get("enabled"):
					entropy_comm_log["outgoing_message"] = post_comm.get("message") or ""
					entropy_comm_log["outgoing_message_pre_planner"] = (
						(outgoing_comm_pre or {}).get("message") or ""
					)
					entropy_comm_log["outgoing_message_board"] = post_comm.get("message") or ""
					entropy_comm_log["message_preserved_after_planner"] = post_comm.get(
						"message_preserved_after_planner"
					)
					entropy_comm_log["selected_mla_attached"] = post_comm.get(
						"selected_mla_attached"
					)
					for key in (
						"intent",
						"role_self",
						"role_partner",
						"message_source",
						"message_template",
						"message_overwrite_reason",
					):
						if post_comm.get(key) is not None:
							entropy_comm_log[key] = post_comm.get(key)
				self._record_entropy_comm_planner_step(
					timestep=ts,
					skill_retrieval_log=skill_retrieval_log or {},
					entropy_comm_log=entropy_comm_log,
					entropy_info=entropy_info,
					outgoing_comm_pre=outgoing_comm_pre or {},
					outgoing_comm_post=post_comm,
					adoption=adoption or {},
					partner_entropy_comm=partner_entropy_comm or {},
					final_ml_action=final_str,
				)
			except Exception:
				pass
		if self._lite_coord_board is not None:
			self._lite_coord_board.publish(
				ts,
				self.agent_index,
				final_str,
				self_held=joint.self_held,
				teammate_message=teammate_message,
			)
		self._sync_wait_timer(final_str)
		self._print_lite_planner_io(
			ts,
			prompt=prompt,
			partner_plan=partner_plan,
			partner_block=partner_block,
			raw_response=response,
			proposed=first_proposed.value,
			final_str=final_str,
			correction_reason=reason if reason and reason != coord_reason else None,
			legal_retry_raw_response=legal_retry_response,
			legal_retry_proposed=(
				legal_retry_proposed.value if legal_retry_proposed else None
			),
			retry_raw_response=retry_response,
			retry_proposed=retry_proposed.value if retry_proposed else None,
			retry_correction_reason=retry_reason,
			coord_reason=coord_reason,
			skill_retrieval_log=skill_retrieval_log,
		)

		messages_sent = getattr(self.planner, "last_query_messages", None) or []
		self._append_llm_log(
			module_name="planner",
			component_role=(
				"Lite scoring planner (allowed-list prompt + legal retry + lite_correct)"
			),
			timestep=ts,
			input_payload={
				"lite_prompt": prompt,
				"legal_retry_prompt": legal_retry_prompt,
				"retry_prompt": retry_prompt,
				"messages": messages_sent,
				"prompt": prompt,
				"skill_retrieval": skill_retrieval_log,
				"partner_plan": partner_plan,
				"partner_plan_block": partner_block or None,
				"partner_message_block": partner_message_block or None,
			},
			output_payload={
				"raw_text": response,
				"parsed_ml_action": parsed_raw,
				"proposed_ml_action": first_proposed.value,
				"legal_retry_raw_text": legal_retry_response,
				"legal_retry_proposed_ml_action": (
					legal_retry_proposed.value if legal_retry_proposed else None
				),
				"retry_raw_text": retry_response,
				"retry_proposed_ml_action": (
					retry_proposed.value if retry_proposed else None
				),
				"retry_correction_reason": retry_reason,
				"final_ml_action": final_str,
				"correction_reason": reason,
				"response": response,
			},
			extra={
				"lite_scoring": True,
				"correction_reason": reason,
				"final_ml_action": final_str,
				"current_ml_action": final_str,
				"entropy_comm": entropy_comm_log,
			},
		)
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "lite_planner_decision",
			"agent_idx": self.agent_index,
			"layout": self.layout,
			"self_held": joint.self_held,
			"partner_held": joint.partner_held,
			"pot_summary": {
				"num_ready": multi_pot.num_ready,
				"num_cooking": multi_pot.num_cooking,
				"num_partial": multi_pot.num_partial,
				"num_empty": multi_pot.num_empty,
			},
			"counter_has_onion": self._counter_has_onion,
			"counter_has_dish": self._counter_has_dish,
			"raw_gpt": response,
			"proposed_action": first_proposed.value,
			"legal_retry_raw_gpt": legal_retry_response,
			"legal_retry_proposed_action": (
				legal_retry_proposed.value if legal_retry_proposed else None
			),
			"retry_raw_gpt": retry_response,
			"retry_proposed_action": (
				retry_proposed.value if retry_proposed else None
			),
			"final_action": final_str,
			"correction_reason": reason,
			"partner_plan": (
				partner_plan.get("final_action") if partner_plan else None
			),
			"teammate_message_sent": teammate_message,
		})
		self.current_ml_action_steps = 0
		return final_str

	def _lite_replan_after_invalid(self, state):
		"""One-shot Planner repair after validate failure (no Explainer loop)."""
		from proagent.lite_coordination import (
			format_partner_message_block,
			format_partner_plan_block,
			resolve_lite_partner_conflict,
		)
		from proagent.lite_scoring_prompt import (
			build_lite_retry_prompt,
			build_lite_scoring_prompt,
		)
		from proagent.lite_scoring_controller import lite_correct_action
		from proagent.overcooked_action_types import (
			MLAction,
			canonicalize_ml_action,
			ml_action_to_executor_string,
		)
		from proagent.overcooked_state_adapter import (
			build_joint_state,
			extract_multi_pot_status,
		)

		joint = build_joint_state(state, self.agent_index, mdp=self.mdp)
		multi_pot = extract_multi_pot_status(state, mdp=self.mdp)
		ts = getattr(state, "timestep", self.current_timestep)
		partner_plan = None
		partner_block = ""
		partner_message_block = ""
		if self._lite_coord_board is not None:
			partner_plan = self._lite_coord_board.get_partner_plan(
				ts, self.agent_index
			)
			partner_block = format_partner_plan_block(
				partner_plan, 1 - self.agent_index
			)
			partner_message_block = format_partner_message_block(
				partner_plan, 1 - self.agent_index
			)
		base_prompt = build_lite_scoring_prompt(
			self.layout,
			self.agent_index,
			joint,
			multi_pot,
			counter_has_onion=self._counter_has_onion,
			counter_has_dish=self._counter_has_dish,
			counter_dish_count=self._counter_dish_count,
			timestep=ts,
			partner_plan_block=partner_block,
			partner_message_block=partner_message_block,
		)
		base_prompt, skill_retrieval_log = self._lite_prompt_with_skill(state, base_prompt)
		invalid_action = self.current_ml_action or MLAction.UNKNOWN.value
		retry_prompt = build_lite_retry_prompt(
			base_prompt,
			invalid_action=invalid_action,
			correction_reason="validate_current_ml_action rejected it in the current state",
			held_object=joint.self_held,
		)
		self.planner.dialog_history_list = []
		self.planner.current_user_message = {
			"role": "user",
			"content": retry_prompt,
		}
		response = self.planner.query(
			key=self.openai_api_key(),
			api_base=self.openai_api_base_url(),
			stop=None,
			trace=True,
		)
		if isinstance(response, str) and "Scene" in response:
			response = response.split("Scene")[0].strip()
		parsed_raw = self.parse_ml_action(response, self.agent_index)
		proposed = canonicalize_ml_action(parsed_raw)
		skip_lite_correct = False
		if skip_lite_correct:
			final, reason = proposed, None
		else:
			final, reason = lite_correct_action(
				proposed,
				joint,
				multi_pot,
				self.layout or "",
				self.agent_index,
				counter_has_onion=self._counter_has_onion,
				counter_has_dish=self._counter_has_dish,
			)
		coord_reason = None
		if self._lite_coord_board is not None:
			final, coord_reason = resolve_lite_partner_conflict(
				final,
				partner_plan,
				self.agent_index,
				joint,
				multi_pot,
				layout=self.layout or "",
			)
			if coord_reason:
				reason = coord_reason
		final_str = ml_action_to_executor_string(final)
		teammate_message = self._lite_fc_help_message(joint, multi_pot)
		if self._lite_coord_board is not None:
			self._lite_coord_board.publish(
				ts,
				self.agent_index,
				final_str,
				self_held=joint.self_held,
				teammate_message=teammate_message,
			)
		self._sync_wait_timer(final_str)
		self._print_lite_planner_io(
			ts,
			prompt=retry_prompt,
			partner_plan=partner_plan,
			partner_block=partner_block,
			raw_response=response,
			proposed=proposed.value,
			final_str=final_str,
			correction_reason=reason if reason and reason != coord_reason else None,
			coord_reason=coord_reason,
			source="lite_replan_after_invalid",
			skill_retrieval_log=skill_retrieval_log,
		)
		messages_sent = getattr(self.planner, "last_query_messages", None) or []
		self._append_llm_log(
			module_name="planner",
			component_role="Lite validation repair planner (one retry, no Explainer)",
			timestep=ts,
			input_payload={
				"lite_prompt": base_prompt,
				"retry_prompt": retry_prompt,
				"messages": messages_sent,
				"skill_retrieval": skill_retrieval_log,
				"partner_plan": partner_plan,
				"partner_plan_block": partner_block or None,
				"partner_message_block": partner_message_block or None,
			},
			output_payload={
				"raw_text": response,
				"parsed_ml_action": parsed_raw,
				"proposed_ml_action": proposed.value,
				"final_ml_action": final_str,
				"correction_reason": reason,
			},
			extra={
				"lite_scoring": True,
				"correction_reason": reason,
				"final_ml_action": final_str,
				"current_ml_action": final_str,
			},
		)
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "lite_replan_after_invalid",
			"failed_skill": invalid_action,
			"raw_gpt": response,
			"proposed_action": proposed.value,
			"final_ml_action": final_str,
			"correction_reason": reason,
			"teammate_message_sent": teammate_message,
		})
		return final_str

	def _build_skill_memory_injection(self, state):
		"""Retrieve top-1 skill node and format injection block (Planner user prompt only)."""
		if not self.use_skill_node:
			return "", {
				"enabled": False,
				"injected": False,
				"reason": "disabled",
			}
		from skill_graph.skill_injector import run_skill_retrieval_and_injection
		try:
			return run_skill_retrieval_and_injection(
				self,
				state,
				enabled=True,
				skill_nodes=self._skill_nodes_cache or [],
				skill_graph=self._skill_graph_cache,
				injection_mode=self.skill_injection_mode,
				top_k=self.skill_retrieval_top_k,
				threshold=self.skill_retrieval_threshold,
				layout=self.layout,
				agent_pair=self.skill_agent_pair,
				path_resolution=self.skill_path_resolution,
				loaded_skill_nodes_count=self.loaded_skill_nodes_count,
				use_skill_edges=self.use_skill_edges,
				edge_hops=self.skill_edge_expansion_hops,
				max_expanded=self.skill_edge_max_expanded,
			)
		except Exception as exc:
			return "", {
				"enabled": True,
				"injected": False,
				"reason": "skill_injection_error",
				"fallback_reason": str(exc),
				"graph_aware": False,
			}


	##################
	'''
	The followings are the Verificator part
	'''
	##################

	def check_current_ml_action_done(self,state):
		"""
		checks if the current ml action is done
		:return: True or False
		"""
		player = state.players[self.agent_index]
		# pot_states_dict = self.mlam.mdp.get_pot_states(state)
		if "pickup" in self.current_ml_action:
			pattern = r"pickup(?:[(]|_)(\w+)(?:[)]|)" # fit both pickup(onion) and pickup_onion
			obj_str = re.search(pattern, self.current_ml_action).group(1)
			return player.has_object() and player.get_object().name == obj_str
		
		elif "fill" in self.current_ml_action:
			return player.held_object.name == 'soup'
		
		elif "put" in self.current_ml_action or "place" in self.current_ml_action:
			return not player.has_object()
		
		elif "deliver" in self.current_ml_action:
			return not player.has_object()
		
		elif "wait" in self.current_ml_action:
			return self.time_to_wait == 0

	def validate_current_ml_action(self, state):
		"""
		make sure the current_ml_action exists and is valid
		"""
		if self.current_ml_action is None:
			return False

		pot_states_dict = self.mdp.get_pot_states(state)
		player = state.players[self.agent_index]
		if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
			soup_cooking = len(pot_states_dict['cooking']) > 0
			soup_ready = len(pot_states_dict['ready']) > 0
			pot_not_full = pot_states_dict["empty"] + self.mdp.get_partially_full_pots(pot_states_dict)
			cookable_pots = self.mdp.get_full_but_not_cooking_pots(pot_states_dict)
		elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
			soup_cooking = len(pot_states_dict['onion']['cooking'])+len(pot_states_dict['tomato']['cooking']) > 0
			soup_ready = len(pot_states_dict['onion']['ready'])+len(pot_states_dict['tomato']['ready']) > 0
			pot_not_full = pot_states_dict["empty"] + pot_states_dict["onion"]['partially_full'] + pot_states_dict["tomato"]['partially_full']
			cookable_pots = pot_states_dict["onion"]['{}_items'.format(self.mdp.num_items_for_soup)] + pot_states_dict["tomato"]['{}_items'.format(self.mdp.num_items_for_soup)] # pot has max onions/tomotos

		
		has_onion = False
		has_tomato = False
		has_dish = False
		has_soup = False
		has_object = player.has_object()
		if has_object:
			has_onion = player.get_object().name == 'onion'
			has_tomato = player.get_object().name == 'tomato'
			has_dish = player.get_object().name == 'dish'
			has_soup = player.get_object().name == 'soup'
		empty_counter = self.mdp.get_empty_counter_locations(state)


		if self.current_ml_action in ["pickup(onion)", "pickup_onion"]:   

			flag2 = len(self.find_motion_goals(state)) == 0 
			if flag2: 
				return False 
			return not has_object and len(self.mdp.get_onion_dispenser_locations()) > 0
		if self.current_ml_action in ["pickup(tomato)", "pickup_tomato"]:
			return not has_object and len(self.mdp.get_tomato_dispenser_locations()) > 0
		elif self.current_ml_action in ["pickup(dish)", "pickup_dish"]:
			flag2 = len(self.find_motion_goals(state)) == 0 
			if flag2: 
				return False 
			return not has_object and len(self.mdp.get_dish_dispenser_locations()) > 0
		elif "put_onion_in_pot" in self.current_ml_action:
			return has_onion and len(pot_not_full) > 0
		elif "put_tomato_in_pot" in self.current_ml_action:
			return has_tomato and len(pot_not_full) > 0
		elif "place_obj_on_counter" in self.current_ml_action:
			return has_object and len(empty_counter) > 0
		elif "fill_dish_with_soup" in self.current_ml_action:
			return has_dish and soup_ready
		elif "deliver_soup" in self.current_ml_action:
			return has_soup
		elif "wait" in self.current_ml_action:
			return 0 < int(self.current_ml_action.split('(')[1][:-1]) <= 20


	def generate_success_feedback(self, state):
		ts = getattr(state, "timestep", self.current_timestep)
		completed = self.current_ml_action
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "skill_completed",
			"completed_skill": completed,
			"completed_ml_action": completed,
		})
		if completed and "deliver_soup" in str(completed):
			self._skill_last_delivery_timestep = ts
		if self.lite_scoring:
			# Lite mode keeps planner stateless; no dialog history append.
			return
		success_feedback = f"### Controller Validation\nPlayer {self.agent_index} succeeded at {self.current_ml_action}. \n"
		print(success_feedback)
		if 'wait' not in success_feedback:
			self.planner.add_msg_to_dialog_history({"role": "user", "content": f'Player {self.agent_index} succeeded at {self.current_ml_action}.'})
		
	def generate_failure_feedback(self, state):
		if self.lite_scoring:
			# Lite mode never invokes Explainer; lite_replan_after_invalid handles
			# the single retry inside action() instead.
			return
		failure_feedback = self.generate_state_prompt(state)
		failure_feedback += f" Player {self.agent_index} failed at {self.current_ml_action}."
		failure_feedback += f" Why did Player {self.agent_index} fail ?"     
		print(f"\n~~~~~~~~ Explainer~~~~~~~~\n{failure_feedback}")  
		failure_message = {"role": "user", "content": failure_feedback}
		self.explainer.current_user_message = failure_message
		failure_explanation = self.explainer.query(
			self.openai_api_key(),
			api_base=self.openai_api_base_url()
		)
		print(failure_explanation)  
		if "wait" not in failure_explanation or self.layout == 'forced_coodination':
			self.explainer.add_msg_to_dialog_history({"role": "user", "content": failure_feedback})
			self.explainer.add_msg_to_dialog_history({"role": "assistant", "content": failure_explanation})
		self.planner.add_msg_to_dialog_history({"role": "user", "content": failure_explanation})

		ts = getattr(state, "timestep", self.current_timestep)
		messages_sent = getattr(self.explainer, "last_query_messages", None) or []
		self._append_llm_log(
			module_name="explainer",
			component_role="Explain why the current MLA failed validation; feed explanation to Planner",
			timestep=ts,
			input_payload={
				"failure_feedback": failure_feedback,
				"messages": messages_sent,
				"prompt": failure_feedback,
			},
			output_payload={
				"raw_text": failure_explanation,
				"failure_explanation": failure_explanation,
				"response": failure_explanation,
			},
			extra={
				"failed_skill": self.current_ml_action,
				"failure_reason": failure_explanation,
			},
		)
		self._skill_last_failure_reason = failure_explanation
		self.episode_decision_log.append({
			"timestep": ts,
			"event": "explainer_after_validation_failure",
			"failed_skill": self.current_ml_action,
			"failure_reason": failure_explanation,
		})

	##################
	'''
	The followings are the Controller part almost inherited from GreedyHumanModel class
	'''
	##################	
		
	def find_shared_counters(self, state, mlam):  
		counter_dicts = query_counter_states(self.mdp, state) 

		counter_list  = get_intersect_counter(state.players_pos_and_or[self.agent_index],
						state.players_pos_and_or[1 - self.agent_index], 
						self.mdp, 
						self.mlam
					)    

		print('counter_list = {}'.format(counter_list))  
		lis = [] 
		for i in counter_list:  
			if counter_dicts[i] == ' ':  
				lis.append(i)
		if (
			getattr(self, "lite_scoring", False)
			and (self.layout or "") == "forced_coordination"
			and self.agent_index == 0
			and "place_obj_on_counter" in (self.current_ml_action or "")
			and lis
		):
			lis = self._fc_sort_counters_near_pots(state, lis)
		available_plans = mlam._get_ml_actions_for_positions(lis)
		return available_plans

	def _fc_sort_counters_near_pots(self, state, empty_counters):
		"""Prefer empty shared-counter tiles closer to pots (FC P0 staging onion)."""
		try:
			pot_locs = list(self.mdp.get_pot_locations() or [])
		except Exception:
			pot_locs = []
		if not pot_locs:
			return empty_counters

		def _manhattan(a, b):
			return abs(a[0] - b[0]) + abs(a[1] - b[1])

		return sorted(
			empty_counters,
			key=lambda c: min(_manhattan(c, p) for p in pot_locs),
		)

	def _lite_wait_should_approach_cooking_pot(self, state) -> bool:
		"""Hold dish + soup cooking soon -> path toward pot (not random wait drift)."""
		if not getattr(self, "lite_scoring", False):
			return False
		from proagent.lite_scoring_controller import (
			_agent_can_deliver_soup,
			_any_pot_cooking,
			_any_pot_cooking_soon,
		)
		from proagent.overcooked_state_adapter import (
			build_joint_state,
			extract_multi_pot_status,
		)

		joint = build_joint_state(state, self.agent_index, mdp=self.mdp)
		if joint.self_held != "dish":
			return False
		if not _agent_can_deliver_soup(self.layout or "", self.agent_index):
			return False
		multi = extract_multi_pot_status(state, mdp=self.mdp)
		return _any_pot_cooking(multi) and _any_pot_cooking_soon(multi)

	def _lite_motion_goals_wait_near_pot(self, state):
		"""Motion goals adjacent to cooking/ready pots (same as fill_dish approach)."""
		am = self.mlam
		player = state.players[self.agent_index]
		pot_states_dict = self.mdp.get_pot_states(state)
		motion_goals = am.pickup_soup_with_dish_actions(
			pot_states_dict, only_nearly_ready=True
		)
		return [
			mg
			for mg in motion_goals
			if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
				player.pos_and_or, mg
			)
		]

	def find_motion_goals(self, state):
		"""
		Generates the motion goals for the given medium level action.
		:param state:
		:return:
		"""
		am = self.mlam
		motion_goals = []
		player = state.players[self.agent_index]
		pot_states_dict = self.mdp.get_pot_states(state)
		counter_objects = self.mdp.get_counter_objects_dict(
			state, list(self.mdp.terrain_pos_dict["X"])
		)
		if self.current_ml_action in ["pickup(onion)", "pickup_onion"]:
			motion_goals = am.pickup_onion_actions_new(state, counter_objects, state.players_pos_and_or, self.agent_index) 


		elif self.current_ml_action in ["pickup(tomato)", "pickup_tomato"]:
			motion_goals = am.pickup_tomato_actions(state, counter_objects)
		elif self.current_ml_action in ["pickup(dish)", "pickup_dish"]:
			motion_goals = am.pickup_dish_actions_new(state, counter_objects , state.players_pos_and_or, self.agent_index)
		elif "put_onion_in_pot" in self.current_ml_action:
			motion_goals = am.put_onion_in_pot_actions(pot_states_dict)
		elif "put_tomato_in_pot" in self.current_ml_action:
			motion_goals = am.put_tomato_in_pot_actions(pot_states_dict)
		elif "place_obj_on_counter" in self.current_ml_action:  
			motion_goals = self.find_shared_counters(state, self.mlam)     
			if len(motion_goals) == 0: 
				motion_goals = am.place_obj_on_counter_actions(state)

		elif "start_cooking" in self.current_ml_action:
			if pkg_resources.get_distribution("overcooked_ai").version == '1.1.0':
				next_order = list(state.all_orders)[0]
				soups_ready_to_cook_key = "{}_items".format(len(next_order.ingredients))
				soups_ready_to_cook = pot_states_dict[soups_ready_to_cook_key]
			elif pkg_resources.get_distribution("overcooked_ai").version == '0.0.1':
				soups_ready_to_cook = pot_states_dict["onion"]['{}_items'.format(self.mdp.num_items_for_soup)] + pot_states_dict["tomato"]['{}_items'.format(self.mdp.num_items_for_soup)]
			only_pot_states_ready_to_cook = defaultdict(list)
			only_pot_states_ready_to_cook[soups_ready_to_cook_key] = soups_ready_to_cook
			motion_goals = am.start_cooking_actions(only_pot_states_ready_to_cook)
		elif "fill_dish_with_soup" in self.current_ml_action:
			motion_goals = am.pickup_soup_with_dish_actions(pot_states_dict, only_nearly_ready=True)
		elif "deliver_soup" in self.current_ml_action:
			motion_goals = am.deliver_soup_actions()
		elif "wait" in self.current_ml_action:
			motion_goals = am.wait_actions(player)
		else:
			raise ValueError("Invalid action: {}".format(self.current_ml_action))

		motion_goals = [
			mg
			for mg in motion_goals
			if self.mlam.motion_planner.is_valid_motion_start_goal_pair(
				player.pos_and_or, mg
			)
		]

		return motion_goals

	def choose_motion_goal(self, start_pos_and_or, motion_goals, state = None):
		"""
		For each motion goal, consider the optimal motion plan that reaches the desired location.
		Based on the plan's cost, the method chooses a motion goal (either boltzmann rationally
		or rationally), and returns the plan and the corresponding first action on that plan.
		"""

		if self.controller_mode == 'new':
			(
				chosen_goal,
				chosen_goal_action,
			) = self.get_lowest_cost_action_and_goal_new(
				start_pos_and_or, motion_goals, state
			)
		else: 
			(
				chosen_goal,
				chosen_goal_action,
			) = self.get_lowest_cost_action_and_goal(
				start_pos_and_or, motion_goals
			)
		return chosen_goal, chosen_goal_action
	
	def get_lowest_cost_action_and_goal(self, start_pos_and_or, motion_goals):
		"""
		Chooses motion goal that has the lowest cost action plan.
		Returns the motion goal itself and the first action on the plan.
		"""
		min_cost = np.Inf
		best_action, best_goal = None, None
		for goal in motion_goals:
			action_plan, _, plan_cost = self.mlam.motion_planner.get_plan(
				start_pos_and_or, goal
			)
			if plan_cost < min_cost:
				best_action = action_plan[0]
				min_cost = plan_cost
				best_goal = goal
		return best_goal, best_action

	
	def get_lowest_cost_action_and_goal_new(self, start_pos_and_or, motion_goals, state): 
		"""
		Chooses motion goal that has the lowest cost action plan.
		Returns the motion goal itself and the first action on the plan.
		"""   
		min_cost = np.Inf
		best_action, best_goal = None, None
		for goal in motion_goals:   
			action_plan, plan_cost = self.real_time_planner(
				start_pos_and_or, goal, state
			)     
			if plan_cost < min_cost:
				best_action = action_plan
				min_cost = plan_cost
				best_goal = goal     
		if best_action is None: 
			# print('\n\n\nBlocking Happend, executing default path\n\n\n')
			# print('current position = {}'.format(start_pos_and_or)) 
			# print('goal position = {}'.format(motion_goals))        
			if np.random.rand() < 0.5:  
				return None, Action.STAY
			else: 
				return self.get_lowest_cost_action_and_goal(start_pos_and_or, motion_goals)
		return best_goal, best_action

	def real_time_planner(self, start_pos_and_or, goal, state):   
		terrain_matrix = {
			'matrix': copy.deepcopy(self.mlam.mdp.terrain_mtx), 
			'height': len(self.mlam.mdp.terrain_mtx), 
			'width' : len(self.mlam.mdp.terrain_mtx[0]) 
		}
		other_pos_and_or = state.players_pos_and_or[1 - self.agent_index]
		action_plan, plan_cost = find_path(start_pos_and_or, other_pos_and_or, goal, terrain_matrix) 

		return action_plan, plan_cost
	
class ProPlanningAgent(ProAgent):
	def __init__(self, model="gpt-5.1"):
		super().__init__(model=model)

