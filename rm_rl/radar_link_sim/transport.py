"""Simulate protocol payload delivery with separate arrival and measurement clocks."""
from collections import Counter, deque
from dataclasses import dataclass
import heapq
import math
import random

from rm_rl.waypoint.protocol27 import MESSAGES
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter


@dataclass(frozen=True)
class Link:
    latency: float = .13
    jitter: float = .025
    loss: float = .01
    active_at: float = 0.
    outages: tuple[tuple[float, float], ...] = ()

    def __post_init__(self):
        if not all(math.isfinite(v) and v >= 0 for v in (self.latency, self.jitter, self.active_at)):
            raise ValueError('invalid link timing')
        if not math.isfinite(self.loss) or not 0 <= self.loss <= 1:
            raise ValueError('invalid packet loss')
        for start, end in self.outages:
            if not 0 <= start < end or not math.isfinite(end):
                raise ValueError('invalid outage interval')


@dataclass(frozen=True)
class SourcePacket:
    command: int
    payload: bytes
    stamp: float

    @property
    def relay_size(self):
        # Bench accounting: command ID, source timestamp and length, plus payload.
        return 7 + len(self.payload)


EDGES = ('direct', 'wireless', 'sentry_receiver', 'sentry_relay')
RELAY_FLUSH_S = .1
RELAY_LIMIT = 30
RELAY_USER_BYTES = 112
EPSILON = 1e-8


class LinkAdapter(ProtocolAdapter):
    """Use the production payload builder and the baseline protocol decoder."""

    def __init__(self, config, team, seed, *, links):
        super().__init__(config, team, seed)
        if set(links) != set(EDGES):
            raise ValueError('a profile must explicitly describe all four segments')
        self.links = links
        self.link_rng = {name: random.Random(seed * 1009 + 31 * i + 4039)
                         for i, name in enumerate(EDGES)}
        self.counts = {name: Counter() for name in EDGES}
        self.queue = []
        self.serial = 0
        self.sentry = {}
        self.next_flush = 0
        self.relay_times = deque()
        self.max_relay_tx_per_second = 0
        self.max_relay_user_bytes = 0
        self.first_usable_s = {}
        self.max_source_age_s = {}

    def schedule(self, edge, sent, packets):
        stats = self.counts[edge]
        stats['attempted_frames'] += 1
        rule = self.links[edge]
        rng = self.link_rng[edge]
        delay = max(0., rule.latency + rng.uniform(-rule.jitter, rule.jitter))
        lost = rng.random() < rule.loss
        arrival = max(sent, round(sent + delay, 9))
        if sent < rule.active_at:
            stats['before_ready'] += 1
        elif any(sent < end and arrival >= start for start, end in rule.outages):
            stats['outage'] += 1
        elif lost:
            stats['random_loss'] += 1
        else:
            self.serial += 1
            heapq.heappush(self.queue, (arrival, self.serial, edge, packets))

    def deliver_until(self, now):
        while self.queue and self.queue[0][0] <= now + EPSILON:
            arrival, _, edge, packets = heapq.heappop(self.queue)
            self.counts[edge]['arrived_frames'] += 1
            for packet in packets:
                cmd, data, stamp = packet.command, packet.payload, packet.stamp
                if edge == 'sentry_receiver':
                    old = self.sentry.get(cmd)
                    if old is None or stamp > old.stamp:
                        self.sentry[cmd] = packet
                    else:
                        self.counts[edge]['superseded_messages'] += 1
                    continue
                route = 'relay' if edge == 'sentry_relay' else edge
                stats = self.counts[edge]
                age = arrival - stamp
                ttl = self.config.fast_ttl_s if MESSAGES[cmd][1] >= 3 else self.config.slow_ttl_s
                self.max_source_age_s[edge] = max(self.max_source_age_s.get(edge, 0.), age)
                prior = self.input.received.get(cmd)
                if prior is not None and stamp <= prior[0]:
                    stats['superseded_messages'] += 1
                elif age > ttl + EPSILON:
                    stats['expired_messages'] += 1
                else:
                    self.input.ingest(cmd, data, stamp, arrival, route)
                    self.first_usable_s.setdefault(f'{cmd:04x}', arrival)
                    stats['accepted_messages'] += 1

    def flush_sentry(self, now):
        packets, size = [], 0
        for packet in self.sentry.values():
            if size + packet.relay_size > RELAY_USER_BYTES:
                self.send_relay(now, packets, size)
                packets, size = [], 0
            packets.append(packet)
            size += packet.relay_size
        if packets:
            self.send_relay(now, packets, size)
        self.sentry.clear()

    def send_relay(self, now, packets, size):
        while self.relay_times and now - self.relay_times[0] >= 1. - EPSILON:
            self.relay_times.popleft()
        if size > RELAY_USER_BYTES or len(self.relay_times) >= RELAY_LIMIT:
            raise AssertionError('0x0301 relay budget exceeded')
        self.relay_times.append(now)
        self.max_relay_tx_per_second = max(self.max_relay_tx_per_second, len(self.relay_times))
        self.max_relay_user_bytes = max(self.max_relay_user_bytes, size)
        self.schedule('sentry_relay', now, tuple(packets))

    def observe(self, frame):
        now = float(frame['time'])
        if not math.isfinite(now) or now < self.last_time:
            raise ValueError('simulation time moved backwards')
        self.last_time = now
        for cmd, (_, rate, route) in MESSAGES.items():
            if route == 'relay' and (not self.config.sentry_relay or cmd == 0x020B and not self.config.ally_relay):
                continue
            if route == 'wireless' and not self.config.enemy_feed:
                continue
            if now + EPSILON < self.next_sample[cmd]:
                continue
            self.next_sample[cmd] = (math.floor(now * rate + EPSILON) + 1) / rate
            packet = SourcePacket(cmd, self.payload(frame, cmd), now)
            edge = 'sentry_receiver' if route == 'relay' else route
            self.schedule(edge, now, (packet,))
        while self.next_flush * RELAY_FLUSH_S <= now + EPSILON:
            tick = round(self.next_flush * RELAY_FLUSH_S, 9)
            self.deliver_until(tick)
            self.flush_sentry(tick)
            self.next_flush += 1
        self.deliver_until(now)
        return self.input.vector(now)

    def audit(self):
        return dict(edges={k: dict(v) for k,v in self.counts.items()},
                    first_usable_s=self.first_usable_s,
                    max_source_age_s=self.max_source_age_s,
                    max_0x0301_frames_per_s=self.max_relay_tx_per_second,
                    max_0x0301_user_bytes=self.max_relay_user_bytes)
