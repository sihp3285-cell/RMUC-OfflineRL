"""Emit and deliver the official 0x0203 fields through a simulated relay."""
import math

import numpy as np

from rm_rl.goal_contract7.task import OBS_DIM as LEGACY_DIM
from rm_rl.waypoint.protocol27 import ProtocolInput
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter as LegacyAdapter

from .relay import POSE_0203, RelayObservation, pack_simulated_relay


class _RelayInput(ProtocolInput):
    def __init__(self, team, config, angle_available):
        super().__init__(team, lambda x, y: (x, y), config)
        self.feedback = RelayObservation(team, config.slow_ttl_s)
        self.angle_available = angle_available

    def ingest(self, cmd, payload, source_time, received_time, route):
        if cmd == 0x0203:
            if route != 'relay':
                raise ValueError('0x0203 must reach the radar through the sentry relay')
            # LegacyAdapter has already applied independent losses to both hops.
            # The timestamp in the user payload is the sentry's receipt time.
            stamp_ms = round(1000. * (source_time + self.config.latency_s))
            packet = pack_simulated_relay(self.team, payload, stamp_ms, self.angle_available)
            if not self.feedback.ingest(packet, received_time):
                return
        super().ingest(cmd, payload, source_time, received_time, route)


class ProtocolAdapter(LegacyAdapter):
    """Reuse the existing sensor schedule and offer a separate eight-field view."""

    def __init__(self, config=None, team='red', seed=0, *, module_mount_deg=None):
        if module_mount_deg is not None and not math.isfinite(module_mount_deg):
            raise ValueError('invalid simulated module mounting angle')
        super().__init__(config, team, seed)
        self.module_mount_deg = module_mount_deg
        self.input = _RelayInput(team, self.config, module_mount_deg is not None)

    def payload(self, frame, cmd):
        payload = super().payload(frame, cmd)
        if cmd != 0x0203 or self.module_mount_deg is None:
            return payload
        robot = next(r for r in frame['robots'] if r['team'] == self.team and int(r['slot']) == 7)
        x, y, _ = POSE_0203.unpack(payload)
        # The lab fixture models a rigid mounting, with +Y as north and angles
        # increasing clockwise. Calibrate the hardware before interpreting yaw.
        angle = (90. - math.degrees(robot['heading']) + self.module_mount_deg) % 360.
        return POSE_0203.pack(x, y, angle)

    def navigation_features(self, now):
        return self.input.feedback.vector(now)


def augment_observation(obs, adapter, now):
    """Append relay-only fields to the existing recovery observation."""
    if obs.shape != (LEGACY_DIM,):
        raise ValueError(f'Expected {LEGACY_DIM} legacy recovery features')
    return np.concatenate((obs, adapter.navigation_features(now))).astype(np.float32)
