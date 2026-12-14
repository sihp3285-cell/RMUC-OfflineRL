import json
from pathlib import Path
import unittest
import numpy as np
from rm_rl.goal_contract7.navigation import Planner,_GRIDS


class NavigationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rm_rl.specialist7.runtime import setup
        setup(json.loads(Path('configs/radar/goal_contract7_aggressive_v1.json').read_text()))
        from rmuc_arena.engine import arena_map
        from rm_rl.continuous_scratch.geometry import Geometry
        cls.geometry=Geometry(arena_map('rmuc2027'))

    def test_cache_order_and_side_do_not_change_hint(self):
        _GRIDS.clear();planner=Planner(self.geometry,'red');a=[10.27,7.78];b=[4.,6.]
        cold=planner.waypoint(a,b)
        planner.route([5.,9.],[2.7,12.])
        warm=planner.waypoint(a,b)
        np.testing.assert_array_equal(cold,warm)
        blue=Planner(self.geometry,'blue');self.assertNotEqual(planner.key,blue.key)
        np.testing.assert_array_equal(cold,blue.waypoint(a,b))

    def test_inflated_origin_can_escape(self):
        planner=Planner(self.geometry)
        origin=[3.0581220196,10.5750570937]
        hint=planner.waypoint(origin,[2.74454546,12.005])
        self.assertIsNotNone(hint);self.assertTrue(planner.safe.valid(hint))


if __name__=='__main__':unittest.main()
