"""Unit and mock-integration tests for teammate schedule auditing and env override."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rm_rl.tunnel_sentry7.ally_audit import (
    audit_episode_teammates,
    render_ally_audit_markdown,
    resolve_ally_registry,
)
from rm_rl.tunnel_sentry7 import env as tunnel_env_mod
from rm_rl.tunnel_sentry7.env import BaseEnv, TunnelAsymmetricArena


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_script(path: Path, body: str) -> tuple[Path, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    resolved = path.resolve()
    return resolved, _sha256(resolved)


class TestAllyAudit7(unittest.TestCase):
    def _make_fixture(self, tmp: Path):
        alpha_path, alpha_sha = _write_script(tmp / "alpha" / "strategy.py", "# alpha teammate\n")
        beta_path, beta_sha = _write_script(tmp / "beta" / "strategy.py", "# beta teammate\n")
        pool = {
            "schema": "temp-pool-test",
            "teammates": [
                {
                    "id": "ally_alpha",
                    "source_path": "alpha/strategy.py",  # relative to tmp root
                    "sha256": alpha_sha,
                },
                {
                    "id": "ally_beta",
                    "source_path": str(beta_path),  # absolute path
                    "sha256": beta_sha,
                },
            ],
        }
        pool_path = tmp / "pool.json"
        pool_path.write_text(json.dumps(pool, ensure_ascii=False, indent=2), encoding="utf-8")
        specs = [
            {
                "suite": "s1",
                "opponent": "opp_a",
                "teammate": "ally_alpha",
                "side": "red",
                "seed": 100,
                "link": "reference",
            },
            {
                "suite": "s1",
                "opponent": "opp_a",
                "teammate": "ally_beta",
                "side": "blue",
                "seed": 101,
                "link": "reference",
            },
        ]
        specs_path = tmp / "specs.json"
        specs_path.write_text(json.dumps(specs, ensure_ascii=False, indent=2), encoding="utf-8")
        episodes = [
            {
                "system": "sys_a",
                "suite": "s1",
                "opponent": "opp_a",
                "teammate": "ally_alpha",
                "side": "red",
                "seed": 100,
                "link": "reference",
                "scheduled_ally_path": str(alpha_path),
                "ally_sha256": alpha_sha,
                "metrics": {"teammate": str(alpha_path), "win": 1, "finished": True},
            },
            {
                "system": "sys_a",
                "suite": "s1",
                "opponent": "opp_a",
                "teammate": "ally_beta",
                "side": "blue",
                "seed": 101,
                "link": "reference",
                "scheduled_ally_path": str(beta_path),
                "ally_sha256": beta_sha,
                "metrics": {"teammate": str(beta_path), "win": 0, "finished": True},
            },
        ]
        return pool_path, specs_path, specs, episodes, (alpha_path, alpha_sha), (beta_path, beta_sha)

    def test_same_basename_strategy_py_collision_fails(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pool_path, _, specs, episodes, (alpha_path, _), (beta_path, _) = self._make_fixture(tmp)
            self.assertEqual(alpha_path.name, "strategy.py")
            self.assertEqual(beta_path.name, "strategy.py")
            self.assertNotEqual(alpha_path, beta_path)

            reg = resolve_ally_registry(pool_path, root=tmp)
            # Point metrics.teammate to beta/strategy.py while schedule expects alpha/strategy.py.
            bad_ep = json.loads(json.dumps(episodes))
            bad_ep[0]["metrics"]["teammate"] = str(beta_path)
            report = audit_episode_teammates(bad_ep, reg, specs=specs, verify_disk_sha256=True)
            self.assertFalse(report["all_ok"])
            self.assertEqual(report["ok_count"], 1)
            self.assertEqual(len(report["mismatches"]), 1)
            self.assertIn("metrics.teammate", report["mismatches"][0]["reason"])

            # Also ensure scheduled_ally_path pointing to the wrong same-basename file fails.
            bad_sched = json.loads(json.dumps(episodes))
            bad_sched[0]["scheduled_ally_path"] = str(beta_path)
            report_sched = audit_episode_teammates(bad_sched, reg, specs=specs, verify_disk_sha256=True)
            self.assertFalse(report_sched["all_ok"])
            self.assertEqual(len(report_sched["mismatches"]), 1)
            self.assertIn("scheduled_ally_path", report_sched["mismatches"][0]["reason"])

    def test_valid_full_path_sha256_disk_and_specs_pass(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pool_path, _, specs, episodes, (alpha_path, alpha_sha), (beta_path, beta_sha) = self._make_fixture(tmp)
            reg = resolve_ally_registry(pool_path, root=tmp)
            self.assertEqual(reg["ally_alpha"]["resolved_path"], str(alpha_path))
            self.assertEqual(reg["ally_alpha"]["sha256"], alpha_sha)
            self.assertEqual(reg["ally_beta"]["resolved_path"], str(beta_path))
            self.assertEqual(reg["ally_beta"]["sha256"], beta_sha)

            report = audit_episode_teammates(episodes, reg, specs=specs, verify_disk_sha256=True)
            self.assertTrue(report["all_ok"])
            self.assertEqual(report["total"], 2)
            self.assertEqual(report["ok_count"], 2)
            self.assertEqual(report["mismatches"], [])
            self.assertEqual(report["missing_fields"], [])
            self.assertEqual(report["unknown_ids"], [])
            self.assertEqual(report["spec_mismatches"], [])

            md = render_ally_audit_markdown(report)
            self.assertIn("PASS · 2/2 局通过", md)
            self.assertIn(str(alpha_path), md)
            self.assertIn(str(beta_path), md)

    def test_sha256_mismatch_and_disk_tampering_detected(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pool_path, _, specs, episodes, (alpha_path, _), _ = self._make_fixture(tmp)
            reg = resolve_ally_registry(pool_path, root=tmp)

            # Tampered recorded ally_sha256.
            bad_hash = json.loads(json.dumps(episodes))
            bad_hash[0]["ally_sha256"] = "0" * 64
            rep_hash = audit_episode_teammates(bad_hash, reg, specs=specs, verify_disk_sha256=False)
            self.assertFalse(rep_hash["all_ok"])
            self.assertEqual(len(rep_hash["mismatches"]), 1)
            self.assertIn("ally_sha256", rep_hash["mismatches"][0]["reason"])

            # Disk file modified after pool registration: only caught when verify_disk_sha256=True.
            alpha_path.write_text("# tampered on disk\n", encoding="utf-8")
            rep_no_disk = audit_episode_teammates(episodes, reg, specs=specs, verify_disk_sha256=False)
            self.assertTrue(rep_no_disk["all_ok"])
            rep_disk = audit_episode_teammates(episodes, reg, specs=specs, verify_disk_sha256=True)
            self.assertFalse(rep_disk["all_ok"])
            self.assertEqual(len(rep_disk["mismatches"]), 1)
            self.assertIn("disk", rep_disk["mismatches"][0]["reason"])

    def test_missing_fields_unknown_id_and_spec_mismatches(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pool_path, _, specs, episodes, _, _ = self._make_fixture(tmp)
            reg = resolve_ally_registry(pool_path, root=tmp)

            # Missing required fields.
            missing = json.loads(json.dumps(episodes))
            missing[0].pop("scheduled_ally_path")
            missing[0].pop("ally_sha256")
            missing[0]["metrics"].pop("teammate")
            rep_missing = audit_episode_teammates(missing, reg, specs=specs)
            self.assertFalse(rep_missing["all_ok"])
            self.assertEqual(len(rep_missing["missing_fields"]), 3)

            # Unknown teammate ID.
            unknown = json.loads(json.dumps(episodes))
            unknown[0]["teammate"] = "nonexistent_ally"
            rep_unknown = audit_episode_teammates(unknown, reg, specs=None)
            self.assertFalse(rep_unknown["all_ok"])
            self.assertEqual(len(rep_unknown["unknown_ids"]), 1)

            # Spec teammate mismatch + missing episode in schedule.
            swapped_specs = json.loads(json.dumps(specs))
            swapped_specs[0]["teammate"] = "ally_beta"
            rep_spec = audit_episode_teammates(episodes[:1], reg, specs=swapped_specs)
            self.assertFalse(rep_spec["all_ok"])
            self.assertGreaterEqual(len(rep_spec["spec_mismatches"]), 2)

    def test_cli_exit_codes_zero_and_one(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pool_path, specs_path, _, episodes, _, (beta_path, _) = self._make_fixture(tmp)
            run_dir = tmp / "run_ok"
            run_dir.mkdir()
            (run_dir / "episodes.json").write_text(json.dumps(episodes), encoding="utf-8")

            cmd_ok = [
                sys.executable,
                "-m",
                "rm_rl.tunnel_sentry7.ally_audit",
                str(run_dir),
                "--pool",
                str(pool_path),
                "--root",
                str(tmp),
                "--specs",
                str(specs_path),
                "--verify-disk",
                "--json",
            ]
            proc_ok = subprocess.run(cmd_ok, capture_output=True, text=True, check=False)
            self.assertEqual(proc_ok.returncode, 0, proc_ok.stderr)
            payload_ok = json.loads(proc_ok.stdout)
            self.assertTrue(payload_ok["all_ok"])
            self.assertEqual(payload_ok["ok_count"], 2)

            # Corrupt metrics.teammate to wrong same-basename strategy.py -> CLI must exit 1.
            bad_dir = tmp / "run_bad"
            bad_dir.mkdir()
            bad_ep = json.loads(json.dumps(episodes))
            bad_ep[0]["metrics"]["teammate"] = str(beta_path)
            (bad_dir / "episodes.json").write_text(json.dumps(bad_ep), encoding="utf-8")
            cmd_bad = list(cmd_ok)
            cmd_bad[3] = str(bad_dir)
            proc_bad = subprocess.run(cmd_bad, capture_output=True, text=True, check=False)
            self.assertEqual(proc_bad.returncode, 1)
            payload_bad = json.loads(proc_bad.stdout)
            self.assertFalse(payload_bad["all_ok"])
            self.assertEqual(len(payload_bad["mismatches"]), 1)

    def test_tunnel_env_reset_overrides_baseline_and_guards_module_path(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            scheduled_path, _ = _write_script(tmp / "scheduled" / "strategy.py", "# scheduled\n")
            wrong_same_name, _ = _write_script(tmp / "wrong" / "strategy.py", "# wrong\n")
            baseline_path, _ = _write_script(tmp / "baseline" / "strategy3_baseline.py", "# baseline\n")

            env = object.__new__(TunnelAsymmetricArena)
            env.ally_path = str(scheduled_path)
            env.chassis_perturb = False
            env.c = {"hysteresis": {}, "boundary": {}}
            env.guard = object()

            captured = {}

            def fake_super_reset(self_env, seed, side, phase="full", **kwargs):
                captured["seed"] = seed
                captured["side"] = side
                captured["phase"] = phase
                captured["teammate"] = kwargs.get("teammate")
                self_env.ally = SimpleNamespace(
                    module=SimpleNamespace(__file__=str(scheduled_path))
                )
                return {"ok": True}

            with patch.object(env, "fresh_strategies"), \
                 patch.object(BaseEnv, "reset", fake_super_reset), \
                 patch.object(tunnel_env_mod, "Boundary", return_value="mock_boundary"), \
                 patch.object(tunnel_env_mod, "TunnelPlanner", return_value="mock_planner"), \
                 patch.object(env, "observation", return_value={"obs": 1}):
                obs = env.reset(27171000, "red", teammate=str(baseline_path))

            self.assertEqual(obs, {"obs": 1})
            self.assertEqual(captured["teammate"], str(scheduled_path))
            self.assertNotEqual(captured["teammate"], str(baseline_path))

            # Same-basename strategy.py from a different directory must raise RuntimeError.
            def fake_super_reset_wrong(self_env, seed, side, phase="full", **kwargs):
                self_env.ally = SimpleNamespace(
                    module=SimpleNamespace(__file__=str(wrong_same_name))
                )
                return {"ok": True}

            with patch.object(env, "fresh_strategies"), \
                 patch.object(BaseEnv, "reset", fake_super_reset_wrong), \
                 patch.object(tunnel_env_mod, "Boundary", return_value="mock_boundary"), \
                 patch.object(tunnel_env_mod, "TunnelPlanner", return_value="mock_planner"), \
                 patch.object(env, "observation", return_value={"obs": 1}):
                with self.assertRaisesRegex(RuntimeError, "Scheduled ally"):
                    env.reset(27171000, "red", teammate=str(baseline_path))


if __name__ == "__main__":
    unittest.main()
