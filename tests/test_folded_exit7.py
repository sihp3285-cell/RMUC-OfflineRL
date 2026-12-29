import unittest
from types import SimpleNamespace
from rm_rl.tunnel_sentry7.runtime import setup_tunnel_runtime
from rm_rl.tunnel_sentry7.tunnel_planner import TunnelPlanner
from rm_rl.recovery_supervisor7.boundary import Boundary
from rm_rl.continuous_scratch.geometry import Geometry


class FoldedExit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup_tunnel_runtime()
        from rmuc_arena.engine import arena_map
        cls.geometry = Geometry(arena_map("rmuc2027"))

    def test_two_sides_and_directions(self):
        for side in ("red", "blue"):
            planner = TunnelPlanner(self.geometry, side)
            for x, y in ((13.03, 1.55), (13.59, 1.52), (14., 13.45)):
                for target in ((1.94, 13.18), (19., 3.)):
                    q = planner.folded_exit((x, y), target)
                    self.assertIsNotNone(q)
                    self.assertTrue(planner.safe.valid(q))
                    self.assertGreater((q[0]-x)*(target[0]-x), 0)

    def test_wall_respawn_only_moves_out(self):
        for side, x, y, centre, target, too_close in (
            ("red", 12.89, 1.41, 1.525, (1.94, 13.18), 1.35),
            ("blue", 15.11, 13.59, 13.475, (19., 3.), 13.65),
        ):
            planner = TunnelPlanner(self.geometry, side)
            q = planner.folded_exit((x, y), target)
            self.assertIsNotNone(q, side)
            self.assertAlmostEqual(float(q[1]), centre, places=5)
            self.assertTrue(planner.safe.valid(q))
            self.assertIsNone(planner.folded_exit((x, too_close), target))

    def test_v4_edges(self):
        planner = TunnelPlanner(self.geometry)
        for pos in [(3.36,8.31),(22.19,2.33),(22.2,2.22),(17.17,13.97)]:
            q = planner.edge_exit(pos)
            self.assertIsNotNone(q, pos)
            self.assertTrue(planner.safe.valid(q))
        for pos in [(10.68,11.35), (11.01,11.07)]:
            q = planner.edge_exit(pos)
            self.assertTrue(planner.safe.valid(q))
            import numpy as np
            self.assertGreater(np.dot(q-pos, np.subtract(pos, (10.976,11.4))), 0)
        for pos, sign in [((10.67,11.46), 1), ((10.71,11.28), -1)]:
            q = planner.edge_exit(pos)
            self.assertTrue(planner.safe.valid(q))
            self.assertAlmostEqual(q[0], pos[0], places=5)
            self.assertGreater(sign*(q[1]-pos[1]), 0)
        self.assertIsNone(planner.edge_exit((2.4,7.5)))
        self.assertIsNone(planner.edge_exit((27,4)))
        self.assertIsNone(planner.edge_exit((14.09,1.37)))
        b = Boundary.__new__(Boundary)
        b.filter, b.last = SimpleNamespace(), {"route_unavailable":True}
        b.task = SimpleNamespace(kind="chase", goal=None, planner=planner, start=0,
                                 budget=120, phase="acquire", inside=False, failure=None)
        b.active_2773 = b.folded_2773 = True
        self.assertIsNotNone(b._exit((14.09,1.37), 1, (19,3)))

    def test_respawn_and_failure(self):
        planner = TunnelPlanner(self.geometry)
        task = SimpleNamespace(kind="recovery", goal=(1.94, 13.18), planner=planner,
                               start=0, budget=120, phase="failed", inside=False,
                               failure="no_net_progress", replans=0)
        b = Boundary.__new__(Boundary)
        b.task, b.filter, b.last = task, SimpleNamespace(), {}
        p = (13.51, 1.48)
        self.assertIsNone(b._exit(p, 25))
        b.folded_2773 = True
        self.assertLess(b._exit(p, 26)[0], 13.)
        self.assertEqual(task.phase, "transit")
        b.last["route_unavailable"] = True
        self.assertIsNone(b._exit(p, 38))
        self.assertIsNone(b._exit(p, 121))
        self.assertIsNone(planner.folded_exit((0., 0.), task.goal))
