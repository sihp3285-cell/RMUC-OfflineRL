"""Unit tests for League v2 manifest integrity, strategy SHA256 verification, and 28-match matrix specs."""
from __future__ import annotations

import hashlib
from pathlib import Path
import unittest

from rm_rl.league_v2.pool import DEFAULT_POOL_V2_PATH, load_pool_v2, resolve_strategy_path
from scripts.arena.eval_league_v2_matrix import build_matrix_v2_specs


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TestLeagueV2(unittest.TestCase):
    def test_pool_v2_manifest_and_sha256(self):
        self.assertTrue(DEFAULT_POOL_V2_PATH.exists())
        pool = load_pool_v2()
        self.assertEqual(pool["schema"], "rmuc2027-league-pool-v2")
        self.assertGreaterEqual(len(pool["opponents"]), 24)
        self.assertGreaterEqual(len(pool["teammates"]), 8)

        opp_ids = [o["id"] for o in pool["opponents"]]
        ally_ids = [t["id"] for t in pool["teammates"]]
        self.assertEqual(len(opp_ids), len(set(opp_ids)))
        self.assertEqual(len(ally_ids), len(set(ally_ids)))
        # Enforce 100% strictly unique SHA256 hashes within opponents and within teammates!
        opp_hashes = [o["sha256"] for o in pool["opponents"]]
        ally_hashes = [t["sha256"] for t in pool["teammates"]]
        self.assertEqual(len(opp_hashes), len(set(opp_hashes)), "Duplicate opponent strategy SHA256!")
        self.assertEqual(len(ally_hashes), len(set(ally_hashes)), "Duplicate teammate strategy SHA256!")

        for req_opp in ("pocket_punisher_focus", "pocket_pincer_flank", "anti_camp_kite"):
            self.assertIn(req_opp, opp_ids)
        for req_ally in ("strategy3_baseline", "aggressive_wingman_ally", "weak_passive_ally"):
            self.assertIn(req_ally, ally_ids)

        for entry in pool["opponents"] + pool["teammates"]:
            p = Path(resolve_strategy_path(entry["source_path"]))
            self.assertTrue(p.exists(), f"Missing {entry['id']}: {p}")
            self.assertEqual(_sha256(p), entry["sha256"], f"SHA256 mismatch for {entry['id']}")

    def test_matrix_v2_specs_balanced_and_valid(self):
        pool = load_pool_v2()
        opp_ids = {o["id"] for o in pool["opponents"]}
        ally_ids = {t["id"] for t in pool["teammates"]}
        specs = build_matrix_v2_specs()
        self.assertEqual(len(specs), 28)
        self.assertEqual(sum(1 for s in specs if s["side"] == "red"), 14)
        self.assertEqual(sum(1 for s in specs if s["side"] == "blue"), 14)
        for s in specs:
            self.assertIn(s["opponent"], opp_ids)
            self.assertIn(s["teammate"], ally_ids)


if __name__ == "__main__":
    unittest.main()
