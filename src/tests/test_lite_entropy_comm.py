"""Unit tests for lite entropy-driven communication helpers."""

import unittest

from proagent.lite_coordination import LiteCoordinationBoard
from proagent.lite_entropy_comm import (
    EntropyInfo,
    build_outgoing_message,
    choose_comm_mode,
    choose_comm_mode_with_policy,
    collect_skill_identifiers,
    compute_coop_uncertainty,
    compute_entropy_info,
    compute_graph_uncertainty,
    decide_partner_message_adoption,
    detect_critical_conflict,
    estimate_entropy_after_partner_message,
    extract_candidate_scores,
    format_entropy_comm_prompt_block,
    infer_partner_message_effects,
    normalized_entropy_from_scores,
    preserve_strategy_message_and_attach_mla,
    build_coordination_contract_guidance,
    _message_implies_delivery_commit,
)


class TestLiteEntropyComm(unittest.TestCase):
    def test_no_candidates_high_h_skill(self):
        self.assertEqual(normalized_entropy_from_scores([]), 1.0)
        self.assertEqual(extract_candidate_scores(None), [])

    def test_single_candidate_zero_entropy(self):
        self.assertEqual(normalized_entropy_from_scores([0.8]), 0.0)

    def test_similar_retrieval_scores_not_saturated(self):
        # Typical injected graph scores — old softmax returned ~0.998.
        h = normalized_entropy_from_scores([0.6816, 0.5695, 0.5621, 0.4793])
        self.assertGreater(h, 0.55)
        self.assertLess(h, 0.92)

    def test_clear_winner_low_skill_entropy(self):
        h = normalized_entropy_from_scores([0.8794, 0.3159])
        self.assertLess(h, 0.55)

    def test_extract_candidate_scores_dedupes_nodes(self):
        log = {
            "selected_nodes": [
                {"node_id": "skill_a", "final_score": 0.7},
                {"node_id": "skill_b", "final_score": 0.5},
            ],
            "expanded_nodes": [
                {"node_id": "skill_a", "final_score": 0.65},
                {"node_id": "skill_c", "final_score": 0.4},
            ],
        }
        self.assertEqual(extract_candidate_scores(log), [0.7, 0.5, 0.4])

    def test_cold_start_defaults_to_intent_broadcast(self):
        mode, reason, dbg = choose_comm_mode_with_policy(
            0.9,
            0.1,
            skill_retrieval_reason="skill_graph_not_found_yet",
            critical_conflict=False,
        )
        self.assertEqual(mode, "intent_broadcast")
        self.assertEqual(reason, "cold_start_default_intent")
        self.assertTrue(dbg.get("cold_start_override"))

    def test_cold_start_critical_upgrades_to_coordination(self):
        mode, reason, _ = choose_comm_mode_with_policy(
            0.9,
            0.7,
            skill_retrieval_reason="skill_graph_not_found_yet",
            critical_conflict=True,
        )
        self.assertEqual(mode, "coordination_request")
        self.assertEqual(reason, "cold_start_critical_conflict")

    def test_high_entropy_without_coop_downgrades_to_intent(self):
        mode, reason, _ = choose_comm_mode_with_policy(
            0.8,
            0.2,
            skill_retrieval_reason="graph_injected",
            critical_conflict=False,
            high_mode_requires_coop=True,
        )
        self.assertEqual(mode, "intent_broadcast")
        self.assertEqual(reason, "high_entropy_but_no_coop_conflict")

    def test_high_entropy_with_coop_stays_coordination(self):
        mode, reason, _ = choose_comm_mode_with_policy(
            0.8,
            0.5,
            skill_retrieval_reason="graph_injected",
            critical_conflict=False,
        )
        self.assertEqual(mode, "coordination_request")
        self.assertEqual(reason, "high_entropy_with_coop_conflict")

    def test_no_uncertain_generic_coordination_message(self):
        msg = build_outgoing_message(
            "coordination_request",
            {"layout": "coordination_ring", "self_status": "holding_nothing"},
            use_layout_templates=True,
        )
        self.assertNotIn("I am uncertain", msg.get("message", ""))

    def test_coordination_ring_cold_start_intent_message(self):
        msg = build_outgoing_message(
            "intent_broadcast",
            {"layout": "coordination_ring"},
            skill_retrieval_log={"reason": "skill_graph_not_found_yet"},
            use_layout_templates=True,
        )
        self.assertIn("middle counter relay", msg.get("message", "").lower())

    def test_coordination_ring_counter_onion_pickup_message(self):
        msg = build_outgoing_message(
            "intent_broadcast",
            {
                "layout": "coordination_ring",
                "self_status": "holding_nothing",
                "teammate_status": "holding_nothing",
                "pot_status": "partial",
                "counter_has_onion": True,
                "counter_has_dish": False,
            },
            use_layout_templates=True,
        )
        self.assertIn("onion", msg.get("message", "").lower())
        self.assertIn("middle counter", msg.get("message", "").lower())
        self.assertEqual(msg.get("intent"), "middle_counter_relay")
        self.assertEqual(
            msg.get("message_template"), "coordination_ring_pickup_counter_onion"
        )

    def test_coordination_ring_stage_onion_message(self):
        msg = build_outgoing_message(
            "intent_broadcast",
            {
                "layout": "coordination_ring",
                "self_status": "holding_onion",
                "teammate_status": "holding_nothing",
                "pot_status": "partial",
                "counter_has_onion": False,
                "counter_has_dish": False,
            },
            selected_mla="place_obj_on_counter",
            use_layout_templates=True,
        )
        self.assertIn("place", msg.get("message", "").lower())
        self.assertIn("middle counter", msg.get("message", "").lower())
        self.assertEqual(
            msg.get("message_template"), "coordination_ring_stage_onion_on_counter"
        )

    def test_vague_ready_soup_message_not_delivery_commit(self):
        self.assertFalse(
            _message_implies_delivery_commit(
                "Urgent: soup may be ready. Please coordinate who fills and delivers."
            )
        )
        guidance = build_coordination_contract_guidance(
            {
                "message": "Urgent: soup is ready — I will pickup_dish and fill/deliver now.",
                "intent": "serve_ready_soup",
                "timestep": 10,
            },
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            {"layout": "counter_circuit", "num_ready": 2, "pot_status": "ready"},
            current_timestep=12,
        )
        self.assertTrue(guidance.get("contract_active"))
        self.assertIn("pickup_dish", guidance.get("prefer_mlas", [])[0])

    def test_ready_soup_coordination_message_actionable(self):
        msg = build_outgoing_message(
            "coordination_request",
            {
                "layout": "counter_circuit",
                "pot_status": "ready",
                "num_ready": 2,
                "self_status": "holding_nothing",
                "teammate_status": "holding_nothing",
            },
            use_layout_templates=True,
        )
        self.assertIn("pickup_dish", msg.get("message", "").lower())
        self.assertEqual(msg.get("intent"), "serve_ready_soup")

    def test_prompt_shows_middle_counter_supply(self):
        block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast", "h_comm": 0.5},
            {"message": "Middle counter has an onion ready."},
            None,
            {"adopted": False},
            layout="coordination_ring",
            current_context={
                "layout": "coordination_ring",
                "counter_has_onion": True,
                "counter_has_dish": False,
            },
        )
        self.assertIn("Middle counter supply", block)
        self.assertIn("onion=yes", block)

    def test_detect_critical_conflict_dual_dish(self):
        critical, rules = detect_critical_conflict(
            {
                "self_status": "holding_dish",
                "teammate_status": "holding_dish",
                "pot_status": "cooking",
            }
        )
        self.assertTrue(critical)
        self.assertIn("both_holding_dish", rules)

    def test_collect_skill_identifiers(self):
        log = {
            "selected_nodes": [
                {
                    "node_id": "coordination_ring_counter_relay_dish",
                    "keywords": ["middle_counter", "handoff"],
                }
            ]
        }
        ids, used = collect_skill_identifiers(log)
        self.assertTrue(any("counter_relay" in u for u in used) or "counter_relay" in " ".join(ids))

    def test_entropy_info_records_policy_fields(self):
        info = compute_entropy_info(
            {"layout": "coordination_ring"},
            {"reason": "skill_graph_not_found_yet"},
            cold_start_intent=True,
        )
        self.assertEqual(info.mode, "intent_broadcast")
        self.assertEqual(info.debug.get("original_mode"), "coordination_request")
        self.assertTrue(info.debug.get("cold_start_override"))

    def test_prompt_block_actionable_without_long_diagnostics(self):
        block = format_entropy_comm_prompt_block(
            {
                "mode": "intent_broadcast",
                "h_skill": 0.99,
                "h_graph": 1.0,
                "h_coop": 0.1,
                "h_comm": 0.7,
            },
            {
                "mode": "intent_broadcast",
                "message": "I will use the middle counter relay for faster handoff.",
            },
            {"message": "I will keep the next pot moving."},
            {"adopted": True},
            layout="coordination_ring",
        )
        self.assertIn("My message to teammate", block)
        self.assertNotIn("Uncertainty summary", block)
        self.assertIn("middle counter", block)

    def test_board_entropy_comm_roundtrip(self):
        board = LiteCoordinationBoard()
        board.update_entropy_comm(
            0,
            {"h_comm": 0.5, "mode": "intent_broadcast"},
            {"mode": "intent_broadcast", "message": "I intend to wait."},
        )
        p1_reads_p0 = board.get_partner_entropy_comm(1)
        self.assertEqual(p1_reads_p0["comm"]["message"], "I intend to wait.")

    def test_delta_reception_partner_delivery_reduces_entropy(self):
        ctx = {
            "layout": "coordination_ring",
            "self_status": "holding_dish",
            "teammate_status": "holding_dish",
            "pot_status": "ready",
        }
        info = EntropyInfo(0.9, 0.5, 0.8, 0.745, "coordination_request", "")
        partner = {"message": "I will handle delivery.", "mode": "intent_broadcast"}
        adoption = decide_partner_message_adoption(
            partner,
            ctx,
            entropy_info=info,
            use_delta_reception=True,
            delta_threshold=0.05,
        )
        self.assertTrue(adoption["adopted"])
        self.assertEqual(adoption["reason"], "entropy_reduced_by_partner_message")
        self.assertEqual(adoption["method"], "delta_h_comm")
        self.assertLess(adoption["delta_h"], 0)
        self.assertIn("partner_commits_delivery", adoption["effects"])

    def test_delta_reception_generic_message_not_adopted(self):
        ctx = {"layout": "coordination_ring", "self_status": "holding_nothing"}
        info = EntropyInfo(0.5, 0.5, 0.5, 0.5, "intent_broadcast", "")
        partner = {
            "message": "I am uncertain. Please share your current plan.",
            "mode": "intent_broadcast",
        }
        adoption = decide_partner_message_adoption(
            partner,
            ctx,
            entropy_info=info,
            use_delta_reception=True,
            delta_threshold=0.05,
        )
        self.assertFalse(adoption["adopted"])
        self.assertEqual(adoption["reason"], "no_entropy_reduction")
        self.assertGreaterEqual(adoption["delta_h"], -0.05)

    def test_delta_reception_counter_relay_in_coordination_ring(self):
        ctx = {"layout": "coordination_ring", "self_status": "holding_onion"}
        info = EntropyInfo(0.9, 0.5, 0.5, 0.68, "intent_broadcast", "")
        partner = {"message": "Use the middle counter relay.", "mode": "intent_broadcast"}
        adoption = decide_partner_message_adoption(
            partner,
            ctx,
            entropy_info=info,
            use_delta_reception=True,
            delta_threshold=0.05,
        )
        self.assertTrue(adoption["adopted"])
        self.assertIn("partner_suggests_counter_relay", adoption["effects"])
        self.assertLess(adoption["delta_h"], 0)

    def test_rule_fallback_when_delta_reception_disabled(self):
        ctx = {"layout": "coordination_ring"}
        info = EntropyInfo(0.9, 0.5, 0.5, 0.7, "intent_broadcast", "")
        partner = {"message": "Please coordinate.", "mode": "coordination_request"}
        adoption = decide_partner_message_adoption(
            partner,
            ctx,
            entropy_info=info,
            use_delta_reception=False,
        )
        self.assertTrue(adoption["adopted"])
        self.assertEqual(adoption["method"], "rule_based")
        self.assertEqual(adoption["reason"], "partner_requests_coordination")

    def test_prompt_block_shows_delta_h_on_adoption(self):
        block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast", "h_comm": 0.72},
            {"message": "I will refill onions."},
            {"message": "I will handle delivery."},
            {
                "adopted": True,
                "reason": "entropy_reduced_by_partner_message",
                "method": "delta_h_comm",
                "delta_h": -0.18,
            },
            layout="coordination_ring",
        )
        self.assertIn("reduced communication uncertainty", block)
        self.assertIn("ΔH_comm = -0.18", block)

    def test_infer_partner_message_effects_delivery(self):
        effects = infer_partner_message_effects(
            {"message": "One agent should handle delivery while the other refills."},
            {"self_status": "holding_dish", "layout": "coordination_ring"},
        )
        self.assertIn("partner_commits_delivery", effects["effects"])
        self.assertGreater(effects["reduces_coop"], 0)

    def test_preserve_layout_message_not_overwritten_by_mla(self):
        pre = {
            "mode": "intent_broadcast",
            "message": "I will use the middle counter relay for faster handoff.",
            "intent": "middle_counter_relay",
            "message_source": "layout_template",
            "message_template": "coordination_ring_counter_relay_intent",
        }
        post = preserve_strategy_message_and_attach_mla(pre, "pickup_onion")
        self.assertEqual(post["message"], pre["message"])
        self.assertEqual(post["selected_mla"], "pickup_onion")
        self.assertTrue(post["message_preserved_after_planner"])
        self.assertEqual(post["intent"], "middle_counter_relay")

    def test_preserve_empty_message_fallback_to_mla(self):
        pre = {"mode": "minimal", "message": ""}
        post = preserve_strategy_message_and_attach_mla(pre, "put_onion_in_pot")
        self.assertEqual(post["message"], "I intend to put_onion_in_pot.")
        self.assertEqual(post["selected_mla"], "put_onion_in_pot")
        self.assertFalse(post["message_preserved_after_planner"])
        self.assertEqual(post["message_overwrite_reason"], "pre_message_empty_or_generic")

    def test_structured_intent_drives_reception(self):
        effects = infer_partner_message_effects(
            {
                "message": "I will use the middle counter relay for faster handoff.",
                "intent": "middle_counter_relay",
                "role_self": "relay_or_stage_item",
                "selected_mla": "pickup_onion",
            },
            {"layout": "coordination_ring"},
        )
        self.assertIn("partner_suggests_counter_relay", effects["effects"])

    def test_build_outgoing_message_layout_structured_fields(self):
        msg = build_outgoing_message(
            "intent_broadcast",
            {"layout": "coordination_ring"},
            skill_retrieval_log={"reason": "skill_graph_not_found_yet"},
            use_layout_templates=True,
        )
        self.assertEqual(msg.get("intent"), "middle_counter_relay")
        self.assertEqual(msg.get("message_source"), "layout_template")
        self.assertEqual(msg.get("role_self"), "relay_or_stage_item")

    def test_adopted_relay_creates_active_contract(self):
        contract = build_coordination_contract_guidance(
            {
                "intent": "middle_counter_relay",
                "message": "I will use the middle counter relay for faster handoff.",
                "selected_mla": "pickup_onion",
                "timestep": 10,
            },
            {
                "adopted": True,
                "reason": "entropy_reduced_by_partner_message",
                "delta_h": -0.12,
            },
            {"layout": "coordination_ring", "timestep": 11},
            contract_ttl_steps=8,
        )
        self.assertTrue(contract["contract_active"])
        self.assertEqual(contract["contract_intent"], "middle_counter_relay")
        self.assertIn("middle counter relay", contract["contract_text"].lower())
        self.assertIn("avoid duplicating", contract["contract_text"].lower())

    def test_ignored_message_no_active_contract(self):
        contract = build_coordination_contract_guidance(
            {"message": "I am uncertain."},
            {"adopted": False, "reason": "no_entropy_reduction"},
            {"layout": "coordination_ring"},
        )
        self.assertFalse(contract["contract_active"])
        self.assertIn("non-binding", contract["contract_text"].lower())

    def test_contract_safety_preserves_immediate_scoring(self):
        contract = build_coordination_contract_guidance(
            {"intent": "middle_counter_relay", "message": "relay"},
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            {"self_status": "holding_soup", "pot_status": "ready"},
        )
        self.assertIn("immediate scoring", contract["safety_note"].lower())
        block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast"},
            {"message": "x"},
            {"message": "relay", "intent": "middle_counter_relay"},
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            current_context={"self_status": "holding_soup", "pot_status": "ready"},
        )
        self.assertIn("holding soup", block.lower())

    def test_prompt_adopted_vs_ignored_contract_sections(self):
        adopted_block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast", "h_comm": 0.6},
            {"message": "I will refill."},
            {
                "message": "I will use the middle counter relay for faster handoff.",
                "intent": "middle_counter_relay",
            },
            {"adopted": True, "reason": "entropy_reduced_by_partner_message", "delta_h": -0.1},
            layout="coordination_ring",
            current_context={"layout": "coordination_ring"},
        )
        ignored_block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast", "h_comm": 0.5},
            {"message": "I will refill."},
            {"message": "I am uncertain. Please share your current plan."},
            {"adopted": False, "reason": "no_entropy_reduction", "delta_h": 0.03},
            layout="coordination_ring",
            current_context={"layout": "coordination_ring"},
        )
        self.assertIn("Entropy-adopted coordination contract", adopted_block)
        self.assertIn("do not change your role only because of it", ignored_block.lower())

    def test_fc_serve_ready_soup_contract_roles(self):
        p0 = build_coordination_contract_guidance(
            {"intent": "serve_ready_soup", "message": "ready", "timestep": 5},
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            {
                "layout": "forced_coordination",
                "agent_idx": 0,
                "counter_has_dish": True,
                "timestep": 6,
            },
            contract_ttl_steps=8,
        )
        p1 = build_coordination_contract_guidance(
            {"intent": "serve_ready_soup", "message": "ready", "timestep": 5},
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            {
                "layout": "forced_coordination",
                "agent_idx": 1,
                "timestep": 6,
            },
            contract_ttl_steps=8,
        )
        self.assertIn("pickup_dish", p0["prefer_mlas"])
        self.assertIn("fill_dish_with_soup", p0["prefer_mlas"])
        self.assertIn("pickup_onion", p0["avoid_mlas"])
        self.assertNotIn("place_obj_on_counter", p0["prefer_mlas"])
        self.assertIn("place_obj_on_counter", p1["prefer_mlas"])
        self.assertIn("fill_dish_with_soup", p1["avoid_mlas"])
        self.assertIn("deliver_soup", p1["avoid_mlas"])

    def test_fc_p1_holding_dish_broadcasts_stage_not_fill(self):
        msg = build_outgoing_message(
            "intent_broadcast",
            {
                "layout": "forced_coordination",
                "agent_idx": 1,
                "self_status": "holding_dish",
                "pot_status": "ready",
            },
            use_layout_templates=True,
        )
        self.assertIn("place", msg["message"].lower())
        self.assertNotIn("fill_dish", msg["message"].lower())

    def test_stale_partner_message_deactivates_contract(self):
        contract = build_coordination_contract_guidance(
            {"intent": "middle_counter_relay", "message": "relay", "timestep": 1},
            {"adopted": True, "reason": "entropy_reduced_by_partner_message"},
            {"layout": "coordination_ring", "timestep": 20},
            current_timestep=20,
            contract_ttl_steps=8,
        )
        self.assertFalse(contract["contract_active"])
        self.assertEqual(contract["contract_reason"], "stale_partner_message")

    def test_prompt_shows_partner_last_selected_action(self):
        block = format_entropy_comm_prompt_block(
            {"mode": "intent_broadcast"},
            {"message": "I will refill onions."},
            {
                "message": "I will use the middle counter relay for faster handoff.",
                "intent": "middle_counter_relay",
                "selected_mla": "pickup_onion",
            },
            {"adopted": True, "method": "delta_h_comm", "delta_h": -0.1},
            layout="coordination_ring",
            current_context={"layout": "coordination_ring"},
        )
        self.assertIn("Partner last selected action: pickup_onion", block)
        self.assertIn("Entropy-adopted coordination contract", block)

    def test_counter_circuit_injected_relay_skill_broadcasts_relay_not_mla(self):
        skill_log = {
            "injected": True,
            "retrieved_node_id": "counter_circuit_relay_onions_via_middle_counters",
        }
        ctx = {
            "layout": "counter_circuit",
            "self_status": "holding_nothing",
            "teammate_status": "holding_nothing",
            "pot_status": "empty",
        }
        out = build_outgoing_message(
            "intent_broadcast",
            ctx,
            selected_mla="pickup_onion",
            skill_retrieval_log=skill_log,
        )
        self.assertIn("middle counter", out["message"].lower())
        self.assertNotEqual(out["message"], "I intend to pickup_onion.")
        self.assertEqual(out["intent"], "middle_counter_relay")
        self.assertEqual(out["layout_message_template"], "coordination_ring_relay_onion_pipeline")


if __name__ == "__main__":
    unittest.main()
