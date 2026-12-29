"""Offline checks for the three installed Arena-1 profiles; no runtime imports."""
import hashlib
import json
import unittest

from scripts.arena.install_arena_100 import ROOT, SOURCE, TUNNEL, rules_for_2773, tunnel_sdk
from rm_rl.league_v2.pool import resolve_strategy_path
from rm_rl.specialist7.runtime import RUNTIME


class Arena100Test(unittest.TestCase):
    def test_rules_are_isolated(self):
        raw = (SOURCE / "config/rules.json").read_bytes()
        self.assertEqual((RUNTIME / "config/rules.json").read_bytes(), raw)
        self.assertEqual((TUNNEL / "config/rules.json").read_text(), rules_for_2773(raw))
        rules = json.loads(rules_for_2773(raw))
        sentry = rules["robot_designs"].pop("2773")
        self.assertTrue(sentry["transform_allowed"])
        self.assertEqual(rules, json.loads(raw))

    def test_sdk_and_simulator(self):
        sdk = (SOURCE / "rmuc_arena/sdk.py").read_text()
        self.assertEqual((TUNNEL / "rmuc_arena/sdk.py").read_text(), tunnel_sdk(sdk))
        for profile in (SOURCE, RUNTIME, TUNNEL):
            self.assertTrue((profile / "simulation/target/release/rmuc-sim").is_file())
        for src in (SOURCE / "simulation/src").rglob("*.rs"):
            self.assertEqual(src.read_bytes(), (TUNNEL / src.relative_to(SOURCE)).read_bytes())

    def test_frozen_v4_scripts(self):
        from pathlib import Path
        pool = json.loads((ROOT / "configs/league/pool_2773_v4.json").read_bytes())
        for item in pool["opponents"] + pool["teammates"]:
            path = Path(resolve_strategy_path(item["source_path"]))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), item["sha256"], item["id"])
