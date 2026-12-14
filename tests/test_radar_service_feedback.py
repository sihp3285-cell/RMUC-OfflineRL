import unittest

import numpy as np

from rm_rl.radar_service_feedback.relay import (
    POSE_0203, RelayObservation, pack_simulated_relay,
)


def packet(team='red', time_ms=1000, xy=(5., 6.), angle=0., valid=True):
    return pack_simulated_relay(team, POSE_0203.pack(*xy, angle), time_ms, valid)


class RelayObservationTests(unittest.TestCase):
    def test_angle_is_not_available_before_delivery(self):
        relay = RelayObservation('red', 2.)
        self.assertFalse(relay.vector(0.25)[2])
        relay.ingest(packet(angle=90.), .26)
        self.assertFalse(relay.vector(.25)[2])
        np.testing.assert_allclose(relay.vector(.30)[:3], [1., 0., 1.], atol=1e-7)

    def test_velocity_uses_two_distinct_sentry_receipt_times(self):
        relay = RelayObservation('red', 2.)
        relay.ingest(packet(time_ms=100, xy=(5., 6.)), .31)
        self.assertFalse(relay.vector(.31)[6])
        relay.ingest(packet(time_ms=1100, xy=(5.8, 5.2)), 1.65)
        np.testing.assert_allclose(relay.vector(1.8)[4:7], [.1, -.1, 1.], atol=1e-7)

    def test_bad_sender_short_packet_and_time_are_rejected(self):
        relay = RelayObservation('red', 2.)
        for data, at in ((packet('blue'), .3), (packet()[:-1], .3), (packet(), float('nan'))):
            with self.assertRaises(ValueError):
                relay.ingest(data, at)

    def test_duplicate_and_out_of_order_messages_do_not_refresh_age(self):
        relay = RelayObservation('red', 2.)
        relay.ingest(packet(time_ms=1100), 1.3)
        self.assertFalse(relay.ingest(packet(time_ms=1100), 2.))
        self.assertFalse(relay.ingest(packet(time_ms=100), 2.1))
        self.assertFalse(relay.vector(3.31)[2])

    def test_dropped_position_and_unverified_mount(self):
        relay = RelayObservation('red', 2.)
        relay.ingest(packet(time_ms=50, valid=False), .3)
        self.assertFalse(relay.vector(.4)[2])
        relay.ingest(packet(time_ms=3050, xy=(5.1, 6.)), 3.3)
        self.assertFalse(relay.vector(3.31)[6])

    def test_red_blue_coordinates_and_angle_have_the_same_canonical_features(self):
        red = RelayObservation('red', 2.)
        blue = RelayObservation('blue', 2.)
        for i in range(2):
            red.ingest(packet('red', time_ms=i*1000, xy=(5.+i, 6.), angle=35.), .3+i)
            blue.ingest(packet('blue', time_ms=i*1000, xy=(23.-i, 9.), angle=215.), .3+i)
        np.testing.assert_allclose(red.vector(1.35), blue.vector(1.35), atol=1e-7)

    def test_wrap_of_the_sentry_clock_keeps_delta(self):
        relay = RelayObservation('red', 2.)
        relay.ingest(packet(time_ms=0xFFFFFFFF-499), .3)
        relay.ingest(packet(time_ms=500, xy=(6., 6.)), 1.3)
        np.testing.assert_allclose(relay.vector(1.31)[4:7], [1./8, 0., 1.])

    def test_out_of_bounds_position_cannot_generate_velocity(self):
        relay = RelayObservation('red',2.)
        relay.ingest(packet(time_ms=10,xy=(-1.,6.)),.3)
        relay.ingest(packet(time_ms=1010,xy=(5.,6.)),1.3)
        self.assertFalse(relay.vector(1.33)[6])
