"""Unit tests for the RMUC 2027 decision-level Sim2Real & anti-comfort-zone evaluation suite."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
import tempfile
import unittest

from rm_rl.realism_eval7.archetypes import generate_strategies
from rm_rl.realism_eval7.diagnostics import analyze_match_trace, summarize_suite
from rm_rl.realism_eval7.perturbations import SentryChassisPerturbation


class TestRealismEval7(unittest.TestCase):
    def test_chassis_perturbation_only_affects_own_sentry(self):
        p = SentryChassisPerturbation(side="red", seed=42, speed_scale=0.8, lag_alpha=0.5)

        def dummy_drive(robot, goal, obs, memory, tolerance=0.35):
            return {"move": (1.0, 0.0), "power": 200}

        wrapped = p.wrap_drive(dummy_drive)
        # Ally infantry (slot 3) should remain untouched
        out_inf = wrapped({"team": "red", "slot": 3}, (5, 5), {}, {})
        self.assertEqual(out_inf["move"], (1.0, 0.0))
        self.assertEqual(p.perturbed_ticks, 0)

        # Enemy sentry (blue slot 7) should remain untouched
        out_foe = wrapped({"team": "blue", "slot": 7}, (5, 5), {}, {})
        self.assertEqual(out_foe["move"], (1.0, 0.0))
        self.assertEqual(p.perturbed_ticks, 0)

        # Own sentry (red slot 7) should be damped & lagged
        out_own = wrapped({"team": "red", "slot": 7}, (5, 5), {}, {})
        self.assertEqual(p.perturbed_ticks, 1)
        mx, my = out_own["move"]
        self.assertLess((mx ** 2 + my ** 2) ** 0.5, 0.85)
        self.assertEqual(out_own["power"], 200)

    def test_generated_strategies_compile_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            fake_base = tmp_dir / "base.py"
            fake_base.write_text(
                "import math\nROLES = {}\ndef weapon(r, c, **kw): return {}\ndef drive(r, g, o, m, t=0.35): return {'move': (0,0)}\n",
                encoding="utf-8",
            )
            fake_shadow = tmp_dir / "shadow.json"
            fake_shadow.write_text(json.dumps({"frames": {"1": [[5, 5]], "3": [[8, 8]], "4": [[8, 4]], "7": [[6, 7]]}}), encoding="utf-8")
            paths = generate_strategies(fake_base, tmp_dir / "out", fake_shadow)
            self.assertEqual(len(paths), 5)
            for name, path in paths.items():
                code = path.read_text(encoding="utf-8")
                compile(code, str(path), "exec")

    def test_trace_diagnostics_and_suite_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            gz_path = Path(tmp) / "trace.jsonl.gz"
            sample_rows = [
                {
                    "time": 1.0,
                    "alive": True,
                    "position": [6.2, 7.5],
                    "goal": [7.0, 7.5],
                    "hp": 400.0,
                    "outpost": {"controller": "red"},
                    "native_audit": {"own_base_hp": 5000, "enemy_base_hp": 4500, "fire": True},
                    "ground_truth_for_audit": [
                        {"team": "red", "slot": 7, "hp": 400, "alive": True, "xy": [6.2, 7.5]},
                        {"team": "blue", "slot": 3, "hp": 200, "alive": True, "xy": [12.0, 7.5]},
                    ],
                    "decision": {"mode": "chase", "supervision": {"action_source": "chase_network"}},
                },
                {
                    "time": 2.0,
                    "alive": True,
                    "position": [9.4, 8.0],
                    "goal": [1.4, 13.0],
                    "hp": 120.0,
                    "outpost": {"controller": "blue"},
                    "native_audit": {"own_base_hp": 4200, "enemy_base_hp": 5000, "fire": False},
                    "ground_truth_for_audit": [
                        {"team": "red", "slot": 7, "hp": 120, "alive": True, "xy": [9.4, 8.0]},
                        {"team": "blue", "slot": 3, "hp": 300, "alive": True, "xy": [14.0, 8.0]},
                        {"team": "blue", "slot": 4, "hp": 300, "alive": True, "xy": [15.0, 8.2]},
                    ],
                    "decision": {"mode": "recovery", "supervision": {"action_source": "recovery_network"}},
                },
            ]
            with gzip.open(gz_path, "wt", encoding="utf-8") as f:
                for r in sample_rows:
                    f.write(json.dumps(r) + "\n")

            metrics = {
                "win": 1.0,
                "damage_dealt": 2400.0,
                "alive_time_s": 400.0,
                "deaths": 0,
                "enemy_control_fraction": 0.25,
                "recovery_needs": 1,
                "recovery_successes": 1,
                "stuck_cmd_s": 1.5,
            }
            diag = analyze_match_trace(gz_path, "red", metrics)
            self.assertEqual(diag["alive_ticks"], 2)
            self.assertEqual(diag["recovery_entry_count"], 1)
            self.assertGreater(diag["recovery_entry_median_m"], 8.0)
            self.assertEqual(diag["focus_fire_ticks"], 1)

            suite_sum = summarize_suite([{"diagnostics": diag}])
            self.assertEqual(suite_sum["n_games"], 1)
            self.assertEqual(suite_sum["win_rate"], 1.0)
            self.assertIn("逆风主动性 (Proactive Play)", suite_sum["radar_scores_0_100"])


if __name__ == "__main__":
    unittest.main()
