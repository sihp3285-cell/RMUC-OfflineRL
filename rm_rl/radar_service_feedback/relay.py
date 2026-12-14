"""Versioned simulation payload carried in the 0x0301 robot-interaction envelope."""
from dataclasses import dataclass
import math
import struct

import numpy as np

from rm_rl.waypoint.radar import canonical_xy

# This sub-ID and version belong to the simulator fixture, not the referee
# specification or an existing team wire format.
POSE_RELAY_SUB_ID = 0x02E1
POSE_RELAY_VERSION = 1
POSE_0203 = struct.Struct('<fff')
INTERACTION_HEADER = struct.Struct('<HHH')
POSE_RELAY_BODY = struct.Struct('<BBI12s')
VELOCITY_SCALE_MPS = 8.

FEATURE_NAMES = (
    'module_heading_sin', 'module_heading_cos', 'module_heading_valid', 'module_heading_rx_age_div5',
    'estimated_vx_div8', 'estimated_vy_div8', 'estimated_velocity_valid', 'estimated_velocity_rx_age_div5',
)


def _ids(team):
    if team == 'red':
        return 7, 9
    if team == 'blue':
        return 107, 109
    raise ValueError('unknown team')


def pack_simulated_relay(team, position_payload, sentry_received_ms, angle_valid):
    if len(position_payload) != POSE_0203.size:
        raise ValueError('invalid 0x0203 size')
    sender, receiver = _ids(team)
    header = INTERACTION_HEADER.pack(POSE_RELAY_SUB_ID, sender, receiver)
    body = POSE_RELAY_BODY.pack(POSE_RELAY_VERSION, int(angle_valid),
                                sentry_received_ms & 0xFFFFFFFF, position_payload)
    return header + body


@dataclass(frozen=True)
class PositionSample:
    sentry_received_ms: int
    radar_arrival_s: float
    xy: tuple[float, float] | None
    module_angle_deg: float | None


class RelayObservation:
    def __init__(self, team, ttl_s):
        _ids(team)
        self.team = team
        self.ttl_s = ttl_s
        self.latest = None
        self.velocity = None

    def ingest(self, payload, radar_arrival_s):
        """Read a verified 0x0301 data segment, without serial frame or CRC bytes."""
        if len(payload) != INTERACTION_HEADER.size + POSE_RELAY_BODY.size:
            raise ValueError('invalid navigation relay length')
        sub_id, sender, receiver = INTERACTION_HEADER.unpack_from(payload)
        if (sub_id, sender, receiver) != (POSE_RELAY_SUB_ID, *_ids(self.team)):
            raise ValueError('unexpected sender, receiver or sub-ID')
        version, angle_valid, stamp, position = POSE_RELAY_BODY.unpack_from(payload, INTERACTION_HEADER.size)
        if version != POSE_RELAY_VERSION or angle_valid not in (0, 1):
            raise ValueError('unknown relay format')
        if not math.isfinite(radar_arrival_s):
            raise ValueError('invalid arrival time')

        elapsed_ms = None
        if self.latest is not None:
            elapsed_ms = (stamp - self.latest.sentry_received_ms) & 0xFFFFFFFF
            if elapsed_ms == 0 or elapsed_ms >= 0x80000000 or radar_arrival_s < self.latest.radar_arrival_s:
                return False

        x, y, angle = POSE_0203.unpack(position)
        xy = canonical_xy(x, y, self.team) if 0. <= x <= 28. and 0. <= y <= 15. else None
        heading = angle if angle_valid and math.isfinite(angle) else None
        previous = self.latest
        self.latest = PositionSample(stamp, radar_arrival_s, xy, heading)
        self.velocity = None
        if elapsed_ms is not None and 500 <= elapsed_ms <= 2000 and xy is not None and previous.xy is not None:
            dt = elapsed_ms / 1000.
            vx, vy = ((a - b) / dt for a, b in zip(xy, previous.xy))
            if math.hypot(vx, vy) <= VELOCITY_SCALE_MPS:
                self.velocity = vx, vy
        return True

    def vector(self, now):
        if not math.isfinite(now):
            raise ValueError('invalid observation time')
        out = np.zeros(len(FEATURE_NAMES), np.float32)
        if self.latest is None:
            out[3] = out[7] = 1.
            return out
        age = now - self.latest.radar_arrival_s
        out[3] = out[7] = np.clip(age / 5., 0., 1.)
        if 0. <= age <= self.ttl_s:
            if self.latest.module_angle_deg is not None:
                # Simulation angle convention, with the same red/blue half-turn
                # that the position decoder uses for canonical coordinates.
                radians = math.radians((self.latest.module_angle_deg + (180. if self.team == 'blue' else 0.)) % 360.)
                out[:3] = math.sin(radians), math.cos(radians), 1.
            if self.velocity is not None:
                out[4:7] = self.velocity[0] / VELOCITY_SCALE_MPS, self.velocity[1] / VELOCITY_SCALE_MPS, 1.
        return out
