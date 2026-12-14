import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from rm_rl.radar_stability.progress import MotionProgress
from rm_rl.radar_stability.policy import StableController
from rm_rl.radar_stability.runtime import SafeCoordinateReceiver
from rm_rl.radar_stability.schedule import DecisionSchedule
from rm_rl.radar_resilience.policy import GuardedController
from test_radar_resilience import observation


class ScheduleTests(unittest.TestCase):
    def test_arms_on_incoming_state_without_consuming_a_slot(self):
        schedule = DecisionSchedule()
        self.assertFalse(schedule.due(observation(clock=False), .25))
        self.assertFalse(schedule.due(observation(field=False), .40))
        self.assertTrue(schedule.due(observation(), .55))
        schedule.commit(.55)
        self.assertFalse(schedule.due(observation(), 1.50))
        self.assertTrue(schedule.due(observation(), 1.55))

    def test_lost_optional_state_has_a_bound_but_missing_position_never_arms(self):
        schedule = DecisionSchedule()
        for tick in range(100):
            self.assertFalse(schedule.due(observation(own=False), tick / 20))
        self.assertFalse(schedule.due(observation(field=False), 5.))
        self.assertTrue(schedule.due(observation(field=False), 5.2))


class ProgressTests(unittest.TestCase):
    def setUp(self):
        self.origin = np.array([6., 6.])
        self.goal = np.array([9., 6.])
        self.map = SimpleNamespace(safe=SimpleNamespace(valid=lambda _p: True),
                                   segment=lambda _a, _b, _escape: True,
                                   guard=SimpleNamespace(height=lambda _p: 0.))

    def test_duplicate_position_frames_are_not_no_progress_evidence(self):
        watch = MotionProgress()
        for tick in range(9):
            self.assertIsNone(watch.update(self.origin, 0., float(tick), self.goal, self.goal, self.map))
        self.assertEqual(watch.samples, 1)

    def test_repeats_have_a_cap_and_new_position_releases_the_detour(self):
        watch = MotionProgress()
        for tick in range(6):
            self.assertIsNone(watch.update(self.origin, float(tick), float(tick),
                                           self.goal, self.goal, self.map))
        point = watch.update(self.origin, 6., 6., self.goal, self.goal, self.map)
        self.assertLess(point[0], self.origin[0])
        self.assertEqual(watch.state, 'detour')
        self.assertIsNone(watch.update(point, 7., 7., point, self.goal, self.map))
        self.assertEqual(watch.events[-1]['event'], 'reached')
        for tick in range(8, 65):
            watch.update(self.origin, float(tick), float(tick), self.goal, self.goal, self.map)
        self.assertEqual(sum(r['event'] == 'started' for r in watch.events), 3)
        self.assertEqual(watch.state, 'hold_after_exhaustion')

    def test_no_safe_intermediate_uses_same_site_hold(self):
        watch = MotionProgress()
        self.map.safe.valid = lambda _p: False
        for tick in range(7):
            reply = watch.update(self.origin, float(tick), float(tick), self.goal, self.goal, self.map)
        np.testing.assert_array_equal(reply, self.origin)
        self.assertEqual(watch.state, 'hold_after_exhaustion')

    def test_exhausted_motion_stops_renewing_the_radar_lease(self):
        with patch.object(GuardedController, '__init__', return_value=None):
            controller = StableController({})
        controller.link_mode = 'normal'
        controller.action_source = 'chase_network'
        controller.progress = SimpleNamespace(state='hold_after_exhaustion',
                                              update=Mock(return_value=np.array([3., 4.])))
        env = SimpleNamespace(frame={'time': 10.}, planner=None,
                              command=SimpleNamespace(last={}, filter=SimpleNamespace(current=self.goal)))
        with patch.object(GuardedController, 'predict', return_value=self.goal):
            self.assertIsNone(controller.predict(env, {'obs': observation()}))
        self.assertEqual(controller.output_mode, 'released_after_exhaustion')
        self.assertIsNone(controller.last_trusted_chase_s)


class ReceiverTests(unittest.TestCase):
    def test_revocation_duplicate_expiry_and_endpoint_validation(self):
        receiver = SafeCoordinateReceiver(lambda p: all(0 < u < 12 for u in p))
        live = dict(battle_active=True, own_available=True)
        self.assertFalse(receiver.offer((30., 2.), .1, .2, **live))
        self.assertFalse(receiver.offer(None, .1, .2, **live))
        self.assertTrue(receiver.offer((3., 4.), 0., .2, **live))
        self.assertFalse(receiver.offer((3., 4.), 0., 1.2, **live))
        self.assertIsNone(receiver.current(1.5, **live))
        self.assertTrue(receiver.offer((3., 4.), 2., 2.1, **live))
        self.assertIsNone(receiver.current(2.2, battle_active=False, own_available=True))
        self.assertFalse(receiver.offer((3., 4.), 2.15, 2.5, **live))
        self.assertTrue(receiver.offer((3., 4.), 2.6, 2.7, **live))
        self.assertIsNone(receiver.current(2.8, battle_active=True, own_available=None))


if __name__ == '__main__':
    unittest.main()
