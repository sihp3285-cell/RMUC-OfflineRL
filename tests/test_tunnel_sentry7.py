"""Isolated runtime physics regression tests for `2773 S27-T` Team Folding Omni Sentry.

Run in its own Python process (AGENTS.md: different Arena runtimes must run in separate processes).
"""
from __future__ import annotations

import math
import unittest

from rm_rl.tunnel_sentry7.env import project_tunnel_safe_goal
from rm_rl.tunnel_sentry7.runtime import TUNNEL_RUNTIME, setup_tunnel_runtime
import numpy as np


class TunnelSentry2773Test(unittest.TestCase):
    def test_project_tunnel_safe_goal_keeps_tunnels_open(self):
        # Upper tunnel (14.4, 13.4) and lower tunnel (13.6, 1.5) must remain untouched!
        g_up = project_tunnel_safe_goal(np.array([9.0, 13.0]), np.array([14.4, 13.4]))
        self.assertAlmostEqual(float(g_up[0]), 14.4, places=2)
        self.assertAlmostEqual(float(g_up[1]), 13.4, places=2)

        g_lo = project_tunnel_safe_goal(np.array([11.0, 1.6]), np.array([15.5, 1.5]))
        self.assertAlmostEqual(float(g_lo[0]), 15.5, places=2)
        self.assertAlmostEqual(float(g_lo[1]), 1.5, places=2)

        # Central highland solid obstacle projects out cleanly to upper/lower wing
        g_mid = project_tunnel_safe_goal(np.array([10.0, 8.0]), np.array([14.0, 8.0]))
        self.assertGreaterEqual(float(g_mid[1]), 12.0)

    def test_2773_physically_folds_and_crosses_lower_tunnel_with_cooling_buff(self):
        self.assertTrue((TUNNEL_RUNTIME / "simulation/target/release/rmuc-sim").is_file())
        setup_tunnel_runtime()
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        import sdk

        lineup = {"1": 2711, "3": 2731, "4": 2732, "6": 2761, "7": 2773}
        m = Match(seed=42, duration=60, map_name="rmuc2027", lineups=mirrored_lineups(lineup, "2027"))
        try:
            arena = m.snapshot()["arena"]
            r0 = next(x for x in m.snapshot()["robots"] if x["team"] == "red" and int(x["slot"]) == 7)
            self.assertEqual(int(r0["model_slot"]), 2773)
            self.assertEqual(r0["role"], "sentry")
            self.assertTrue(r0["transform_allowed"])

            wps = [(11.5, 1.52), (17.0, 1.52), (19.5, 3.5)]
            wi = 0
            max_fold = 0.0
            max_x = 0.0
            max_cool = 1.0
            for _ in range(260):
                f = m.snapshot()
                r = next(x for x in f["robots"] if x["team"] == "red" and int(x["slot"]) == 7)
                max_fold = max(max_fold, float(r.get("transform_progress", 0.0)))
                max_x = max(max_x, float(r["x"]))
                max_cool = max(max_cool, float(r.get("cooling_multiplier", 1.0)))
                g = wps[wi]
                if math.hypot(r["x"] - g[0], r["y"] - g[1]) < 0.7 and wi < len(wps) - 1:
                    wi += 1
                    g = wps[wi]
                need_tf = (wi == 1) or (11.5 <= r["x"] <= 16.0 and r["y"] <= 2.6)
                mv = sdk.navigate(dict(r, transform_progress=1.0 if need_tf else 0.0), g, arena)
                m.step({"red": {"7": {"move": mv, "transform": need_tf, "power": 200}}, "blue": {}})

            self.assertGreaterEqual(max_fold, 0.99, "2773 must fully fold under 250mm tunnel roof")
            self.assertGreaterEqual(max_x, 16.5, "2773 must physically traverse lower tunnel into enemy half")
            self.assertGreaterEqual(max_cool, 1.45, "2773 must earn RMUC 2027 tunnel_through cooling buff")
        finally:
            m.close()


if __name__ == "__main__":
    unittest.main()
