from dataclasses import replace
import struct
import unittest

from rm_rl.radar_link_sim.transport import EDGES, Link, LinkAdapter, SourcePacket
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig
import test_protocol27


class RadarLinkTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_protocol27.SimulatorBoundaryTests()
        self.links = {edge: Link(latency=0., jitter=0., loss=0.) for edge in EDGES}

    def adapter(self):
        return LinkAdapter(RadarConfig(), 'red', 42, links=self.links)

    def test_wireless_parser_start_does_not_block_other_routes(self):
        self.links['wireless'] = replace(self.links['wireless'], active_at=2., latency=.2)
        adapter = self.adapter()
        for tick in range(44):
            features = adapter.observe(self.fixture.frame(tick / 20))
        self.assertIsNone(value(features, 'enemy.7.x'))
        self.assertIsNotNone(value(features, 'ally.7.x'))
        self.assertIsNotNone(value(features, 'ally.7.hp'))
        features = adapter.observe(self.fixture.frame(2.2))
        self.assertIsNotNone(value(features, 'enemy.7.x'))
        audit = adapter.audit()
        self.assertEqual(audit['first_usable_s']['0a01'], 2.2)
        self.assertEqual(audit['edges']['wireless']['before_ready'], 100)

    def test_wireless_packet_cannot_be_fresh_when_late(self):
        self.links['wireless'] = replace(self.links['wireless'], latency=.8)
        adapter = self.adapter()
        for tick in range(21):
            features = adapter.observe(self.fixture.frame(tick / 20))
        self.assertIsNone(value(features, 'enemy.7.x'))
        self.assertIsNotNone(value(features, 'ally.7.x'))
        counts = adapter.audit()['edges']['wireless']
        self.assertGreater(counts['expired_messages'], 0)
        self.assertNotIn('accepted_messages', counts)

    def test_out_of_order_packet_does_not_replace_newer_position(self):
        self.links['wireless'] = replace(self.links['wireless'], latency=.5)
        adapter = self.adapter()
        old = bytearray(24)
        new = bytearray(24)
        struct.pack_into('<HH', old, 20, 450, 700)
        struct.pack_into('<HH', new, 20, 900, 700)
        adapter.schedule('wireless', 0., (SourcePacket(0x0A01, bytes(old), 0.),))
        self.links['wireless'] = replace(self.links['wireless'], latency=0.)
        adapter.schedule('wireless', .1, (SourcePacket(0x0A01, bytes(new), .1),))
        adapter.deliver_until(.5)
        self.assertAlmostEqual(value(adapter.input.vector(.5), 'enemy.7.x'), 9., places=5)
        self.assertEqual(adapter.audit()['edges']['wireless']['superseded_messages'], 1)

    def test_relay_disconnect_expires_position_and_recovers_on_new_frame(self):
        self.links['sentry_relay'] = replace(self.links['sentry_relay'], outages=((1., 4.),))
        adapter = self.adapter()
        for tick in range(80):
            features = adapter.observe(self.fixture.frame(tick / 20))
            if tick == 40:
                self.assertIsNotNone(value(features, 'ally.7.x'))
        self.assertIsNone(value(features, 'ally.7.x'))
        self.assertIsNotNone(value(features, 'ally.7.hp'))
        self.assertIsNotNone(value(features, 'enemy.7.x'))
        features = adapter.observe(self.fixture.frame(4.))
        self.assertIsNotNone(value(features, 'ally.7.x'))
        self.assertEqual(adapter.input.received[0x0203][:2], (4., 4.))
        self.assertGreater(adapter.audit()['edges']['sentry_relay']['outage'], 0)

    def test_relay_packing_obeys_both_limits_at_full_input_rate(self):
        adapter = self.adapter()
        for tick in range(101):
            adapter.observe(self.fixture.frame(tick / 20))
        audit = adapter.audit()
        self.assertLessEqual(audit['max_0x0301_frames_per_s'], 30)
        self.assertLessEqual(audit['max_0x0301_user_bytes'], 112)
        self.assertEqual(len(audit['first_usable_s']), 15)
        self.assertGreater(audit['edges']['sentry_receiver']['attempted_frames'],
                           audit['edges']['sentry_relay']['attempted_frames'])


if __name__ == '__main__':
    unittest.main()
