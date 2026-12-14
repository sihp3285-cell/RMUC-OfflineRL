"""Runtime entry point for a validated packet bridge and a 1 Hz decision loop."""
from types import SimpleNamespace
import math

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.specialist7.boundary import Boundary
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig, canonical_xy

from .handoff import LatestFrames
from .policy import GuardedController, apply_coordinate


class RadarRuntime:
    """One instance per match. The transport owns timestamps and calibration."""

    def __init__(self, config, team, arena_geometry, field_to_arena, arena_to_field):
        if not callable(arena_to_field):
            raise ValueError('inverse coordinate calibration required')
        self._team = team
        self._arena_to_field = arena_to_field
        self._mailbox = LatestFrames(team, field_to_arena, RadarConfig(**config['sensor']))
        self._policy = GuardedController(config)
        self._env = SimpleNamespace(guard=arena_geometry, frame={},
                                    planner=Planner(arena_geometry, team, config['lineup']['7']),
                                    command=Boundary(config['hysteresis'], config['boundary']))
        self._last_active = False
        self._coordinate_issued_s = None

    def offer(self, frame):
        return self._mailbox.offer(frame)

    def decide(self, now):
        features = self._mailbox.snapshot(now)
        env = self._env
        env.frame['time'] = now
        active = localization(features) is not None and value(features, 'ally.7.alive') != 0
        row = dict(obs=env.command.vector(features, now), decision_active=active,
                   rnn_reset=not active or not self._last_active)
        self._last_active = active
        raw = self._policy.predict(env, row)
        goal = apply_coordinate(env, features, raw, now)
        self._coordinate_issued_s = None
        if goal is None:
            return None
        physical = canonical_xy(*map(float, goal), self._team)
        x, y = self._arena_to_field(*physical)
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        guarded = self._policy.output_mode == 'bridge_one_tick'
        self._coordinate_issued_s = self._policy.last_trusted_chase_s if guarded else now
        return float(x), float(y)

    def audit(self, now):
        """Local telemetry for the bridge. Coordinates are returned by decide()."""
        return dict(**self._policy.audit(), coordinate_issued_s=self._coordinate_issued_s,
                    ingress=self._mailbox.audit(now))
