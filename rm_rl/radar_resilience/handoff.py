"""Bounded frame handoff and coordinate expiry for a decoded-packet bridge."""
from collections import Counter
from dataclasses import dataclass
import math
from threading import Lock

from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.waypoint.protocol27 import MESSAGES, ProtocolInput


@dataclass(frozen=True)
class ReceivedFrame:
    command: int
    payload: bytes
    source_s: float
    received_s: float
    route: str


class LatestFrames:
    """One pending frame per command. A single consumer owns the decoder."""

    def __init__(self, team, field_to_arena, config=None):
        self._input = ProtocolInput(team, field_to_arena, config)
        self._pending = {}
        self._latest_source = {}
        self._last_rx = {}
        self._counts = Counter()
        self._queue_lock = Lock()
        self._decode_lock = Lock()

    def offer(self, frame):
        """Accept CRC-checked frames whose two times share a monotonic timebase."""
        info = MESSAGES.get(frame.command)
        if (info is None or len(frame.payload) != info[0] or frame.route != info[2]
                or not math.isfinite(frame.source_s) or not math.isfinite(frame.received_s)
                or frame.source_s > frame.received_s):
            with self._queue_lock:
                self._counts['invalid_frame'] += 1
            return False
        with self._queue_lock:
            self._last_rx[frame.route] = max(frame.received_s, self._last_rx.get(frame.route, -math.inf))
            if frame.received_s - frame.source_s > self._ttl(info[1]) + 1e-8:
                self._counts['expired_on_receive'] += 1
                return False
            if frame.source_s <= self._latest_source.get(frame.command, -math.inf):
                self._counts['out_of_order_or_duplicate'] += 1
                return False
            payload = bytes(frame.payload)
            if frame.command in self._pending:
                self._counts['replaced_pending'] += 1
            self._latest_source[frame.command] = frame.source_s
            self._pending[frame.command] = ReceivedFrame(frame.command, payload, frame.source_s,
                                                         frame.received_s, frame.route)
            return True

    def snapshot(self, now):
        with self._decode_lock:
            if not math.isfinite(now) or now < self._input.last_time:
                raise ValueError('decision clock moved backwards')
            with self._queue_lock:
                ready = [self._pending.pop(cmd) for cmd, frame in tuple(self._pending.items())
                         if frame.received_s <= now]
            counts = Counter()
            for frame in ready:
                rate = MESSAGES[frame.command][1]
                if now - frame.source_s > self._ttl(rate):
                    counts['expired_before_decision'] += 1
                try:
                    self._input.ingest(frame.command, frame.payload, frame.source_s,
                                       frame.received_s, frame.route)
                except ValueError:
                    counts['decode_error'] += 1
                else:
                    counts['decoded'] += 1
            with self._queue_lock:
                self._counts.update(counts)
            return self._input.vector(now)

    def _ttl(self, rate):
        config = self._input.config
        return config.fast_ttl_s if rate >= 3 else config.slow_ttl_s

    def audit(self, now):
        with self._decode_lock, self._queue_lock:
            return dict(counts=dict(self._counts), pending=len(self._pending),
                        last_received_s=dict(self._last_rx),
                        source_age_s={f'{cmd:04x}': now - data[0] for cmd, data in self._input.received.items()})


class CoordinateLease:
    """Receiver-side reference for one match, using the request's original issue time."""

    def __init__(self, ttl_s=1.5):
        if not math.isfinite(ttl_s) or ttl_s <= 0:
            raise ValueError('invalid coordinate lifetime')
        self.ttl_s = ttl_s
        self.issued_s = -math.inf
        self.received_s = math.inf
        self.point = None

    def accept(self, point, issued_s, received_s):
        try:
            x, y = point
            valid = all(map(math.isfinite, (x, y, issued_s, received_s)))
        except (TypeError, ValueError):
            return False
        if not valid or not self.issued_s < issued_s <= received_s < issued_s + self.ttl_s:
            return False
        self.issued_s = issued_s
        self.received_s = received_s
        self.point = (float(x), float(y))
        return True

    def current(self, now):
        return self.point if self.received_s <= now < self.issued_s + self.ttl_s else None


# Critical records fit together inside the first 0x0301 bundle. Preserve
# arrival order within the auxiliary group.
RELAY_PRIORITY = {0x0203: 0, 0x0201: 1, 0x0208: 2}


def relay_order(commands):
    return sorted(commands, key=lambda cmd: RELAY_PRIORITY.get(cmd, len(RELAY_PRIORITY)))


class PriorityLinkAdapter(LinkAdapter):
    def flush_sentry(self, now):
        self.sentry = {cmd: self.sentry[cmd] for cmd in relay_order(self.sentry)}
        super().flush_sentry(now)
