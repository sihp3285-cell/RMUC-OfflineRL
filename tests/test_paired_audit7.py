"""Independent unit & integration tests for paired flip audit & 0.50/0.40 threshold sweep."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rm_rl.tunnel_sentry7.paired_audit import (
    PAIR_KEY_FIELDS,
    audit_paired_flips,
    load_episodes,
    make_paired_threshold_specs,
    render_paired_audit_markdown,
)
from scripts.arena.eval_tunnel_sentry7 import (
    DEFAULT_SEED_BASE,
    DUAL_V1_PRIMARY_HP_ENTER,
    build_dual_v1_primary_kwargs,
    build_eval_specs,
    write_paired_audit,
)


def _ep(
    system: str,
    *,
    suite: str = "base_strong",
    opponent: str = "opus_guard",
    teammate: str = "strategy3_baseline",
    side: str = "red",
    seed: int = 27171000,
    link: str = "reference",
    win: int = 0,
    damage: float = 2000.0,
    deaths: int = 2,
    stuck: float = 20.0,
    finished: bool = True,
) -> dict:
    return {
        "system": system,
        "suite": suite,
        "opponent": opponent,
        "teammate": teammate,
        "side": side,
        "seed": seed,
        "link": link,
        "metrics": {
            "win": win,
            "finished": finished,
            "damage_dealt": damage,
            "deaths": deaths,
        },
        "diagnostics": {
            "stuck_cmd_s": stuck,
        },
    }


def _synthetic_pool() -> dict:
    tiers = [
        ("base_strong", 2),
        ("expanded_builtin", 2),
        ("historical_exploiter", 1),
        ("anti_pocket_exploiter", 1),
        ("anti_tunnel_exploiter", 1),
    ]
    opponents = []
    for tier, n in tiers:
        for i in range(n):
            opponents.append({"id": f"{tier}_opp_{i}", "tier": tier})
    teammates = [{"id": f"ally_{i}"} for i in range(4)]
    return {"opponents": opponents, "teammates": teammates}


class TestPairedAuditUnit(unittest.TestCase):
    def test_complete_paired_flips_mcnemar_and_deltas(self):
        sys_a, sys_b = "D_dual_v1_primary_2773", "D_dual_v1_primary_2773_hp40"
        # 6 pairs across 2 suites:
        #   base_strong: (1,1) both_win, (0,0) both_loss, (1,0) a_only
        #   expanded_builtin: (0,1), (0,1), (0,1) -> 3 b_only
        pairs = [
            ("base_strong", "opp_0", "red", 100, 1, 1, 20.0, 15.0, 2000.0, 2300.0, 3, 2),
            ("base_strong", "opp_0", "blue", 101, 0, 0, 30.0, 24.0, 1800.0, 1900.0, 4, 3),
            ("base_strong", "opp_1", "red", 102, 1, 0, 10.0, 12.0, 2500.0, 2100.0, 1, 2),
            ("expanded_builtin", "opp_2", "red", 200, 0, 1, 28.0, 18.0, 1500.0, 2200.0, 5, 3),
            ("expanded_builtin", "opp_2", "blue", 201, 0, 1, 26.0, 20.0, 1600.0, 2100.0, 4, 2),
            ("expanded_builtin", "opp_3", "red", 202, 0, 1, 22.0, 16.0, 1700.0, 2400.0, 3, 2),
        ]
        records = []
        for suite, opp, side, seed, wa, wb, sa, sb, da, db, ka, kb in pairs:
            records.append(_ep(sys_a, suite=suite, opponent=opp, side=side, seed=seed, win=wa, stuck=sa, damage=da, deaths=ka))
            records.append(_ep(sys_b, suite=suite, opponent=opp, side=side, seed=seed, win=wb, stuck=sb, damage=db, deaths=kb))

        res = audit_paired_flips(records, sys_a, sys_b, match_seed=True)
        self.assertEqual(res["pair_key_fields"], PAIR_KEY_FIELDS)
        self.assertTrue(res["is_complete_paired"])
        self.assertEqual(res["paired_count"], 6)
        self.assertEqual(res["both_win"], 1)
        self.assertEqual(res["both_loss"], 1)
        self.assertEqual(res["a_only_wins"], 1)
        self.assertEqual(res["b_only_wins"], 3)
        self.assertEqual(res["net_win_diff"], 2)
        self.assertEqual(len(res["flips"]), 4)
        # Discordant (1, 3) -> two-sided exact binomial p = 2 * (1 + 4) / 16 = 0.625
        self.assertAlmostEqual(res["mcnemar_exact_p"], 0.625, places=9)

        # Stuck diffs (B - A): [-5, -6, +2, -10, -6, -6] -> mean = -31/6, median = -6.0
        self.assertEqual(res["deltas"]["stuck_cmd_s"]["count"], 6)
        self.assertAlmostEqual(res["deltas"]["stuck_cmd_s"]["mean"], -31.0 / 6.0, places=6)
        self.assertAlmostEqual(res["deltas"]["stuck_cmd_s"]["median"], -6.0, places=6)
        # Damage diffs: [+300, +100, -400, +700, +500, +700] -> mean = +1900/6
        self.assertAlmostEqual(res["deltas"]["damage_dealt"]["mean"], 1900.0 / 6.0, places=6)
        # Deaths diffs: [-1, -1, +1, -2, -2, -1] -> mean = -1.0
        self.assertAlmostEqual(res["deltas"]["deaths"]["mean"], -1.0, places=6)

        # Suite breakdown
        self.assertEqual(set(res["by_suite"].keys()), {"base_strong", "expanded_builtin"})
        exp = res["by_suite"]["expanded_builtin"]
        self.assertEqual(exp["b_only_wins"], 3)
        self.assertEqual(exp["a_only_wins"], 0)
        self.assertAlmostEqual(exp["mcnemar_exact_p"], 0.25, places=9)

    def test_mcnemar_exact_p_boundary_cases(self):
        # 0/0 discordant -> p = 1.0
        recs_00 = [
            _ep("A", seed=1, win=1), _ep("B", seed=1, win=1),
            _ep("A", seed=2, win=0), _ep("B", seed=2, win=0),
        ]
        self.assertAlmostEqual(audit_paired_flips(recs_00, "A", "B")["mcnemar_exact_p"], 1.0)

        # 3/0 discordant -> p = 0.25
        recs_30 = []
        for s in (10, 11, 12):
            recs_30.extend([_ep("A", seed=s, win=1), _ep("B", seed=s, win=0)])
        res_30 = audit_paired_flips(recs_30, "A", "B")
        self.assertEqual(res_30["a_only_wins"], 3)
        self.assertEqual(res_30["b_only_wins"], 0)
        self.assertAlmostEqual(res_30["mcnemar_exact_p"], 0.25, places=9)

        # 0/3 discordant -> p = 0.25
        recs_03 = []
        for s in (20, 21, 22):
            recs_03.extend([_ep("A", seed=s, win=0), _ep("B", seed=s, win=1)])
        self.assertAlmostEqual(audit_paired_flips(recs_03, "A", "B")["mcnemar_exact_p"], 0.25, places=9)

    def test_missing_duplicate_and_mismatched_seed_detection(self):
        # 1 valid pair, 1 missing in A, 1 missing in B, 1 duplicate in A
        recs = [
            _ep("A", opponent="ok", seed=1, win=1),
            _ep("B", opponent="ok", seed=1, win=0),
            _ep("B", opponent="miss_a", seed=2, win=1),
            _ep("A", opponent="miss_b", seed=3, win=0),
            _ep("A", opponent="dup", seed=4, win=1),
            _ep("A", opponent="dup", seed=4, win=0),
            _ep("B", opponent="dup", seed=4, win=1),
        ]
        res = audit_paired_flips(recs, "A", "B", match_seed=True)
        self.assertFalse(res["is_complete_paired"])
        self.assertEqual(res["paired_count"], 1)
        self.assertEqual(len(res["missing_in_a"]), 1)
        self.assertEqual(res["missing_in_a"][0]["opponent"], "miss_a")
        self.assertEqual(len(res["missing_in_b"]), 1)
        self.assertEqual(res["missing_in_b"][0]["opponent"], "miss_b")
        self.assertEqual(len(res["duplicate_keys"]), 1)
        self.assertEqual(res["duplicate_keys"][0]["count_a"], 2)
        self.assertEqual(res["duplicate_keys"][0]["count_b"], 1)

        # Mismatched seed detected when match_seed=True, paired when match_seed=False
        mismatch = [
            _ep("A", opponent="opp_x", seed=100, win=0),
            _ep("B", opponent="opp_x", seed=999, win=1),
        ]
        r_strict = audit_paired_flips(mismatch, "A", "B", match_seed=True)
        self.assertFalse(r_strict["is_complete_paired"])
        self.assertEqual(r_strict["paired_count"], 0)
        self.assertEqual(len(r_strict["missing_in_a"]), 1)
        self.assertEqual(len(r_strict["missing_in_b"]), 1)

        r_loose = audit_paired_flips(mismatch, "A", "B", match_seed=False)
        self.assertTrue(r_loose["is_complete_paired"])
        self.assertEqual(r_loose["paired_count"], 1)
        md_loose = render_paired_audit_markdown(r_loose)
        self.assertIn("已忽略种子", md_loose)

    def test_make_paired_threshold_specs_unique_and_nonmutating(self):
        base = [
            {"suite": "s1", "opponent": "o1", "teammate": "t1", "side": "red", "link": "reference", "chassis_perturb": False, "seed": 100},
            {"suite": "s1", "opponent": "o1", "teammate": "t1", "side": "blue", "link": "reference", "chassis_perturb": False, "seed": 101},
            {"suite": "s2", "opponent": "o2", "teammate": "t2", "side": "red", "link": "wireless_delay", "chassis_perturb": True, "seed": 102},
        ]
        snapshot = copy.deepcopy(base)
        # Intentionally pass a colliding start seed (100) to verify skip-collision guarantee
        fresh = make_paired_threshold_specs(base, 100)
        self.assertEqual(base, snapshot)
        self.assertEqual(len(fresh), len(base))
        old_seeds = {s["seed"] for s in base}
        new_seeds = {s["seed"] for s in fresh}
        self.assertEqual(len(new_seeds), len(base))
        self.assertTrue(old_seeds.isdisjoint(new_seeds))
        for b, f in zip(base, fresh):
            for k in ("suite", "opponent", "teammate", "side", "link", "chassis_perturb"):
                self.assertEqual(b[k], f[k])

        with self.assertRaises(ValueError):
            make_paired_threshold_specs(base, -1)
        with self.assertRaises(ValueError):
            make_paired_threshold_specs(base, True)

    def test_load_episodes_markdown_and_cli(self):
        recs = [
            _ep("A", seed=500, win=0, stuck=25.0, damage=1800.0, deaths=4),
            _ep("B", seed=500, win=1, stuck=15.0, damage=2400.0, deaths=2),
        ]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ep_file = d / "episodes.json"
            ep_file.write_text(json.dumps(recs, ensure_ascii=False), encoding="utf-8")

            self.assertEqual(len(load_episodes(d)), 2)
            self.assertEqual(len(load_episodes(ep_file)), 2)

            r_md = subprocess.run(
                [sys.executable, "-m", "rm_rl.tunnel_sentry7.paired_audit", str(d), "--sys-a", "A", "--sys-b", "B"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_md.returncode, 0, msg=r_md.stderr)
            self.assertIn("# 配对审计", r_md.stdout)
            self.assertIn("胜负互换局", r_md.stdout)

            r_js = subprocess.run(
                [sys.executable, "-m", "rm_rl.tunnel_sentry7.paired_audit", str(ep_file), "--sys-a", "A", "--sys-b", "B", "--json"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_js.returncode, 0, msg=r_js.stderr)
            parsed = json.loads(r_js.stdout)
            self.assertTrue(parsed["is_complete_paired"])
            self.assertEqual(parsed["net_win_diff"], 1)

            # Incomplete file returns exit code 1
            inc_file = d / "incomplete.json"
            inc_file.write_text(json.dumps(recs[:1]), encoding="utf-8")
            r_inc = subprocess.run(
                [sys.executable, "-m", "rm_rl.tunnel_sentry7.paired_audit", str(inc_file), "--sys-a", "A", "--sys-b", "B"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_inc.returncode, 1)


class TestEvalTunnelThresholdIntegration(unittest.TestCase):
    def test_dual_v1_primary_050_vs_040_kwargs_parity(self):
        self.assertEqual(
            DUAL_V1_PRIMARY_HP_ENTER,
            {"D_dual_v1_primary_2773": 0.50, "D_dual_v1_primary_2773_hp40": 0.40},
        )
        kw50 = build_dual_v1_primary_kwargs(0.50)
        kw40 = build_dual_v1_primary_kwargs(0.40)
        diff_keys = [k for k in set(kw50) | set(kw40) if kw50.get(k) != kw40.get(k)]
        self.assertEqual(diff_keys, ["deep_hp_enter"])
        self.assertEqual(kw50["deep_hp_enter"], 0.50)
        self.assertEqual(kw40["deep_hp_enter"], 0.40)
        self.assertTrue(kw50["disable_legacy_mdn"])
        self.assertTrue(kw50["unstick_in_recovery"])

        for bad in (0.0, -0.2, 1.5):
            with self.assertRaises(ValueError):
                build_dual_v1_primary_kwargs(bad)

    def test_eval_specs_fresh_seed_and_paired_audit_end_to_end(self):
        pool = _synthetic_pool()
        for mode, expected_n in (("quick12", 12), ("quick16", 16), ("full52", 14)):
            base = build_eval_specs(pool, mode, seed_base=DEFAULT_SEED_BASE)
            fresh = build_eval_specs(pool, mode, seed_base=27171000)
            self.assertEqual(len(base), expected_n)
            self.assertEqual(len(fresh), expected_n)
            self.assertTrue({s["seed"] for s in base}.isdisjoint({s["seed"] for s in fresh}))
            self.assertEqual(len({s["seed"] for s in fresh}), expected_n)
            for b, f in zip(base, fresh):
                for k in ("suite", "opponent", "teammate", "side", "link", "chassis_perturb"):
                    self.assertEqual(b[k], f[k])

        # End-to-end write_paired_audit on fresh-seed 0.50 vs 0.40 specs inside TemporaryDirectory
        fresh_specs = build_eval_specs(pool, "full52", seed_base=27171000)
        recs = []
        for idx, sp in enumerate(fresh_specs):
            recs.append(
                _ep(
                    "D_dual_v1_primary_2773",
                    suite=sp["suite"], opponent=sp["opponent"], teammate=sp["teammate"],
                    side=sp["side"], seed=sp["seed"], link=sp["link"],
                    win=0, stuck=26.0, damage=2000.0, deaths=3,
                )
            )
            recs.append(
                _ep(
                    "D_dual_v1_primary_2773_hp40",
                    suite=sp["suite"], opponent=sp["opponent"], teammate=sp["teammate"],
                    side=sp["side"], seed=sp["seed"], link=sp["link"],
                    win=1 if idx < 3 else 0, stuck=21.0, damage=2250.0, deaths=2,
                )
            )

        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            res = write_paired_audit(out, recs, "D_dual_v1_primary_2773", "D_dual_v1_primary_2773_hp40")
            self.assertTrue(res["is_complete_paired"])
            self.assertEqual(res["paired_count"], len(fresh_specs))
            self.assertEqual(res["b_only_wins"], 3)
            self.assertEqual(res["a_only_wins"], 0)
            self.assertAlmostEqual(res["mcnemar_exact_p"], 0.25, places=9)
            self.assertAlmostEqual(res["deltas"]["stuck_cmd_s"]["mean"], -5.0, places=6)
            self.assertTrue((out / "paired_audit.json").exists())
            md = (out / "paired_audit.md").read_text(encoding="utf-8")
            self.assertIn("D_dual_v1_primary_2773_hp40", md)
            self.assertIn("观测键全部一一配对", md)


if __name__ == "__main__":
    unittest.main()
