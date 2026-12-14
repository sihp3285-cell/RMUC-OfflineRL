from concurrent.futures import ThreadPoolExecutor
import struct
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from rm_rl.radar_link_sim.transport import EDGES, Link, SourcePacket
from rm_rl.radar_resilience.handoff import CoordinateLease, LatestFrames, PriorityLinkAdapter, ReceivedFrame
from rm_rl.radar_resilience.policy import GuardedController, LinkReadiness, apply_coordinate
from rm_rl.recovery_supervisor7.policy import Controller
from rm_rl.waypoint.protocol27 import FIELDS, FIELD_INDEX, FEATURE_DIM, MESSAGES, value
from rm_rl.waypoint.radar import RadarConfig


def observation(*, clock=True, clock_age=0., remaining=200., field=True, enemy_age=0., own=True):
    obs = np.zeros(FEATURE_DIM, dtype=np.float32)

    def put(name, number, age=0.):
        i = FIELD_INDEX[name]
        obs[3*i:3*i+3] = (number / FIELDS[i].scale, 1., age / 5.)

    if clock:
        put('remaining_s', remaining, clock_age)
    else:
        obs[3*FIELD_INDEX['remaining_s']+2] = clock_age / 5.
    if field:
        put('ally.outpost.ally_control_full', 0.)
    if own:
        put('ally.7.x', 3.)
        put('ally.7.y', 4.)
    if enemy_age is not None:
        put('enemy.7.x', 12., enemy_age)
        put('enemy.7.y', 8., enemy_age)
    return obs


class ReadinessTests(unittest.TestCase):
    def test_nominal_start_passes_and_missing_match_cannot_publish(self):
        link = LinkReadiness()
        self.assertEqual(link.update(observation(), .25, True), 'normal')
        self.assertEqual(link.update(observation(clock=False), 1.25, True), 'stop')
        self.assertEqual(link.reason, 'match_status_unavailable')
        self.assertEqual(link.update(observation(field=False), 2.25, True), 'limited')
        self.assertEqual(link.update(observation(field=False), 3.25, True), 'limited')
        self.assertEqual(link.update(observation(), 4.25, True), 'normal')

    def test_late_radio_needs_two_distinct_source_samples(self):
        link = LinkReadiness()
        self.assertEqual(link.update(observation(enemy_age=None), 0., True), 'limited')
        self.assertEqual(link.update(observation(enemy_age=.1), 1., True), 'limited')
        self.assertEqual(link.update(observation(enemy_age=.4), 1.3, True), 'limited')
        self.assertEqual(link.update(observation(enemy_age=.1), 2., True), 'normal')
        self.assertEqual(link.update(observation(own=False), 3., True), 'stop')

    def test_recovered_own_position_does_not_require_new_wireless_confirmation(self):
        link = LinkReadiness()
        self.assertEqual(link.update(observation(), .25, True), 'normal')
        self.assertEqual(link.update(observation(own=False), 1.25, False), 'stop')
        self.assertEqual(link.update(observation(), 2.25, True), 'normal')

    def test_match_clock_grace_is_bounded_and_respects_a_new_phase(self):
        link = LinkReadiness()
        self.assertEqual(link.update(observation(clock_age=1.25), 1.25, True), 'normal')
        self.assertEqual(link.update(observation(clock=False, clock_age=2.25), 2.25, True), 'normal')
        self.assertEqual(link.update(observation(clock=False, clock_age=3.25), 3.25, True), 'stop')
        self.assertEqual(link.update(observation(remaining=0), 4.25, True), 'normal')
        self.assertEqual(link.update(observation(clock=False, clock_age=.25), 5.25, True), 'stop')

    def test_withheld_target_clears_previous_hysteresis_without_checking_a_fake_point(self):
        boundary = SimpleNamespace(filter=SimpleNamespace(current=(3., 4.), pending=(5., 6.)),
                                   apply=Mock())
        env = SimpleNamespace(command=boundary)
        self.assertIsNone(apply_coordinate(env, observation(), None, 1.))
        self.assertIsNone(boundary.filter.current)
        self.assertIsNone(boundary.filter.pending)
        self.assertFalse(boundary.last['raw_invalid'])
        boundary.apply.assert_not_called()

    def test_only_an_accepted_target_can_bridge_and_only_for_one_tick(self):
        for rejected in (False, True):
            with self.subTest(rejected=rejected):
                with patch.object(Controller, '__init__', return_value=None):
                    controller = GuardedController({'sensor': {}})
                controller.action_source = 'chase_network'
                controller.last_trusted_chase_s = 0.
                command = SimpleNamespace(filter=SimpleNamespace(current=np.array([6., 7.]), pending=None),
                                          last={'route_unavailable': rejected})
                env = SimpleNamespace(command=command, frame={'time': 1.},
                                      planner=SimpleNamespace(safe=SimpleNamespace(valid=lambda p: True)))
                row = {'obs': observation(enemy_age=None), 'decision_active': True}
                with patch.object(Controller, 'predict', return_value=np.array([8., 9.])):
                    goal = controller.predict(env, row)
                    self.assertEqual(controller.output_mode, 'hold_position' if rejected else 'bridge_one_tick')
                    np.testing.assert_allclose(goal, [3., 4.] if rejected else [6., 7.])
                    env.frame['time'] = 2.
                    np.testing.assert_allclose(controller.predict(env, row), [3., 4.])
                    self.assertEqual(controller.output_mode, 'hold_position')


class HandoffTests(unittest.TestCase):
    def test_latest_frame_wins_under_concurrent_arrival(self):
        mailbox = LatestFrames('red', lambda x, y: (x, y))

        def offer(i):
            payload = struct.pack('<fff', i, 4., 0.)
            return mailbox.offer(ReceivedFrame(0x0203, payload, i / 20, i / 20 + .1, 'relay'))

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(offer, [7, 4, 3, 6, 1, 8, 5, 2]))
        self.assertEqual(mailbox.audit(.55)['pending'], 1)
        self.assertAlmostEqual(value(mailbox.snapshot(.55), 'ally.7.x'), 8.)
        self.assertFalse(offer(8))
        self.assertIsNone(value(mailbox.snapshot(2.5), 'ally.7.x'))

    def test_expired_and_future_frames_are_kept_out_of_observation(self):
        mailbox = LatestFrames('red', lambda x, y: (x, y))
        self.assertFalse(mailbox.offer(ReceivedFrame(0x0A01, bytes(24), 0., .7, 'wireless')))
        stale = ReceivedFrame(0x0A01, bytes(24), 0., .55, 'wireless')
        self.assertTrue(mailbox.offer(stale))
        self.assertIsNone(value(mailbox.snapshot(.5), 'enemy.7.x'))
        self.assertEqual(mailbox.audit(.5)['pending'], 1)
        self.assertIsNone(value(mailbox.snapshot(.8), 'enemy.7.x'))
        self.assertEqual(mailbox.audit(.8)['counts']['expired_before_decision'], 1)

    def test_relay_first_frame_contains_all_three_critical_records(self):
        links = {edge: Link(latency=0., jitter=0., loss=0.) for edge in EDGES}
        relay = PriorityLinkAdapter(RadarConfig(), 'red', 42, links=links)
        commands = (0x020B, 0x0202, 0x0204, 0x020D, 0x0208, 0x0203, 0x0201)
        relay.sentry = {cmd: SourcePacket(cmd, bytes(MESSAGES[cmd][0]), 1.) for cmd in commands}
        relay.flush_sentry(1.)
        events = sorted(relay.queue)
        self.assertEqual(len(events), 2)
        self.assertEqual([p.command for p in events[0][3]][:3], [0x0203, 0x0201, 0x0208])
        self.assertLessEqual(relay.audit()['max_0x0301_user_bytes'], 112)

    def test_delayed_or_duplicate_target_cannot_extend_original_lease(self):
        lease = CoordinateLease(ttl_s=1.5)
        self.assertIsNone(lease.current(0.))
        self.assertTrue(lease.accept((2., 3.), 1., 1.2))
        self.assertIsNone(lease.current(1.1))
        self.assertFalse(lease.accept((2., 3.), 1., 2.3))
        self.assertEqual(lease.current(2.49), (2., 3.))
        self.assertIsNone(lease.current(2.5))
        self.assertFalse(lease.accept((4., 6.), 2., 3.5))
        self.assertFalse(lease.accept(None, 3., 3.6))
        self.assertTrue(lease.accept((4., 6.), 3., 3.6))
        self.assertFalse(lease.accept((10., 10.), 2.9, 3.7))
        self.assertEqual(lease.current(3.7), (4., 6.))


if __name__ == '__main__':
    unittest.main()
