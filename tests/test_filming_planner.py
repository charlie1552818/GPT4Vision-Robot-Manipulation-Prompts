"""Automated contract & closed-loop verification tests for the adapted GPT4Vision filming planner."""

from __future__ import annotations

import unittest

from vlm import scene_analyzer, video_analyzer
from vlm.high_level_planning import task_planner


class FilmingPlannerTests(unittest.TestCase):
    def test_desktop_b_plan_forbids_forged_arrival(self):
        directive = video_analyzer.video_understanding([], route="desktop_B", mock=True)
        scene = scene_analyzer.scene_understanding(
            None, directive, route="desktop_B", task_id="20261228_B_TEST01", mock=True
        )
        p = task_planner.planner(mock=True)
        plan = p.generate(directive, scene)
        seq = plan["task_cohesion"]["task_sequence"]
        self.assertTrue(any(s.startswith("verify_composition(") for s in seq))
        self.assertFalse(any(s.startswith("move_to_viewpoint(") for s in seq))
        self.assertEqual(p.validate_plan(plan, scene), [])
        events, manifest = p.compile_to_agent_events(plan, route="desktop_B", task_id="20261228_B_TEST01")
        self.assertTrue(any(e["state"] == "composition_ready" for e in events))
        self.assertEqual([c["view_role"] for c in manifest["clips"]], ["front_logo", "right_texture"])

    def test_mobile_a_plan_waits_for_arrived_before_recording(self):
        directive = video_analyzer.video_understanding([], route="mobile_A", mock=True)
        scene = scene_analyzer.scene_understanding(
            None, directive, route="mobile_A", task_id="20261228_A_TEST01", mock=True
        )
        p = task_planner.planner(mock=True)
        plan = p.generate(directive, scene)
        events, _ = p.compile_to_agent_events(plan, route="mobile_A", task_id="20261228_A_TEST01")
        first_arrived = next(i for i, e in enumerate(events) if e["state"] == "arrived")
        first_record = next(i for i, e in enumerate(events) if e["action"] == "record_clip")
        self.assertLess(first_arrived, first_record)

    def test_serial_timeout_blocks_recording(self):
        directive = video_analyzer.video_understanding([], route="desktop_B", mock=True, inject_fault="timeout")
        scene = scene_analyzer.scene_understanding(
            None, directive, route="desktop_B", task_id="20261228_B_FLT10", mock=True, inject_fault="timeout"
        )
        p = task_planner.planner(mock=True)
        plan = p.generate(directive, scene)
        seq = plan["task_cohesion"]["task_sequence"]
        self.assertEqual(len(seq), 1)
        self.assertTrue(seq[0].startswith("abort_run("))
        events, _ = p.compile_to_agent_events(
            plan, route="desktop_B", task_id="20261228_B_FLT10", inject_fault="timeout"
        )
        self.assertFalse(any(e["action"] == "record_clip" for e in events))
        self.assertTrue(any(e["state"] == "pending_confirm" for e in events))

    def test_reconcile_blocks_false_positive_completion(self):
        directive = video_analyzer.video_understanding([], route="desktop_B", mock=True)
        scene = scene_analyzer.scene_understanding(
            None, directive, route="desktop_B", task_id="20261228_B_FP01", mock=True
        )
        p = task_planner.planner(mock=True)
        plan = p.generate(directive, scene)
        # Planner must NOT blindly populate verified_environment before verification
        self.assertEqual(p.verified_environment, {})
        verdict = p.reconcile_with_verification(
            plan,
            {
                "front_readable_sec": 3.5,
                "side_readable_sec": 1.2,  # below 2.0s threshold!
                "center_hit_rate": 0.88,
                "mean_sharpness": 62.0,
                "digital_zoom_ratio": 1.0,
                "final_duration_sec": 13.0,
                "model_claimed_success": True,
            },
        )
        self.assertFalse(verdict["verified_pass"])
        self.assertTrue(verdict["false_positive_blocked"])
        self.assertEqual(p.verified_environment, {})

        # Once verified metrics pass, verified_environment updates cleanly
        ok_verdict = p.reconcile_with_verification(
            plan,
            {
                "front_readable_sec": 4.1,
                "side_readable_sec": 3.8,
                "center_hit_rate": 0.91,
                "mean_sharpness": 74.0,
                "digital_zoom_ratio": 1.05,
                "final_duration_sec": 14.0,
                "model_claimed_success": True,
            },
        )
        self.assertTrue(ok_verdict["verified_pass"])
        self.assertTrue(p.verified_environment.get("verified_by_independent_qa"))

    def test_reset_history_balanced_messages(self):
        p = task_planner.planner(mock=True)
        initial_len = len(p.messages)
        p.reset_history()
        self.assertEqual(len(p.messages), initial_len)
        for idx, msg in enumerate(p.messages):
            self.assertEqual(msg["sender"], "user" if idx % 2 == 0 else "assistant")


if __name__ == "__main__":
    unittest.main()
