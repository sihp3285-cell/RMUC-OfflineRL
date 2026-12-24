from types import SimpleNamespace
import unittest
import numpy as np

from rm_rl.tunnel_sentry7.corridor import (
    alternate_route, corridor_blocked, project_multi_route_goal as project,
)


class GeometryTest(unittest.TestCase):
    def test_deck_and_tunnels(self):
        for goal in [(12, 7), (16, 8), (14, 9), (14, 6), (14, 13), (14, 2)]:
            np.testing.assert_allclose(project(None, goal), goal)
        np.testing.assert_allclose(project(None, (14, 8), keep_central_deck=False), (14, 12.6))

    def test_closed_pillar_and_planner(self):
        for goal in [(13, 6.5), (14, 7.5), (15, 8.5), (14, 8.5)]:
            x, y = project(None, goal)
            self.assertFalse(13 <= x <= 15 and 6.5 <= y <= 8.5)
            self.assertTrue(5.2 < y < 9.8)
        planner = SimpleNamespace(safe=SimpleNamespace(valid=lambda p: p[0] >= 13),
                                  points=[[13, 7], [12, 7], [16, 7]])
        np.testing.assert_allclose(project(None, (12, 7), planner), (16, 7))

    def test_segment_and_alternatives(self):
        a, b = (0, 0), (4, 0)
        obstacles = [(2, 0)]
        self.assertTrue(corridor_blocked(a, b, obstacles, .5))
        self.assertFalse(corridor_blocked(a, a, obstacles, .5))
        self.assertEqual(alternate_route(a, b, [(2, 0), (2, 3), (2, 2)], obstacles, .5), (2, 2))
        self.assertIsNone(alternate_route(a, b, [(2, 0)], obstacles, .5))
