"""Poll the decoded radio bridge and publish only validated, paced XY goals."""
import math
from types import SimpleNamespace

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.radar_resilience.handoff import CoordinateLease, LatestFrames
from rm_rl.radar_resilience.policy import apply_coordinate
from rm_rl.recovery_supervisor7.policy import Controller
from rm_rl.specialist7.boundary import Boundary
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig, canonical_xy

from .policy import StableController
from .schedule import DecisionSchedule


class StableRadarRuntime:
    """One instance per match; poll at ingress cadence using the common match clock."""

    _controller_type = StableController
    _schedule_type = DecisionSchedule

    def __init__(self, config, team, arena_geometry, field_to_arena, arena_to_field):
        if not callable(arena_to_field):
            raise ValueError('inverse coordinate calibration required')
        self.team = team
        self.arena_to_field = arena_to_field
        self.mailbox = LatestFrames(team, field_to_arena, RadarConfig(**config['sensor']))
        self.controller = self._controller_type(config, return_enabled=True)
        self.schedule = self._schedule_type()
        self.env = SimpleNamespace(guard=arena_geometry, frame={},
                                   planner=Planner(arena_geometry, team, config['lineup']['7']),
                                   command=Boundary(config['hysteresis'], config['boundary']))
        self.last_active = False
        self.issued_s = None

    def offer(self, frame):
        return self.mailbox.offer(frame)

    def poll(self, now):
        self.issued_s = None
        features = self.mailbox.snapshot(now)
        if not self.schedule.due(features, now):
            return None
        self.schedule.commit(now)
        self.env.frame['time'] = now
        active = localization(features) is not None and value(features, 'ally.7.alive') != 0
        row = dict(obs=self.env.command.vector(features, now), decision_active=active,
                   rnn_reset=not active or not self.last_active)
        self.last_active = active
        raw = self.controller.predict(self.env, row)
        goal = apply_coordinate(self.env, features, raw if active else None, now)
        if goal is None:
            return None
        x, y = self.arena_to_field(*canonical_xy(*map(float, goal), self.team))
        if not math.isfinite(x) or not math.isfinite(y):
            return None
        self.issued_s = (self.controller.last_trusted_chase_s
                         if getattr(self.controller, 'output_mode', None) == 'bridge_one_tick' else now)
        return float(x), float(y)

    def audit(self, now):
        return dict(**self.controller.audit(), coordinate_issued_s=self.issued_s,
                    ingress=self.mailbox.audit(now))


class BaselineSchedule(DecisionSchedule):
    def due(self, features, now):
        if self.last_decision_s is None:
            return localization(features) is not None
        return super().due(features, now)


class BaselineRadarRuntime(StableRadarRuntime):
    """Frozen baseline entry point for replay and controlled comparisons."""

    _controller_type = Controller
    _schedule_type = BaselineSchedule


class SafeCoordinateReceiver:
    """Reference adapter that releases the host navigator when its lease is invalid."""

    def __init__(self, valid_endpoint, ttl_s=1.5):
        self.lease = CoordinateLease(ttl_s)
        self.valid_endpoint = valid_endpoint
        self.revoked_s = -math.inf

    def _eligible(self, now, battle_active, own_available):
        if battle_active is True and own_available is True:
            return True
        self.revoked_s = max(self.revoked_s, now)
        self.lease.point = None
        return False

    def offer(self, point, issued_s, now, *, battle_active, own_available):
        if not self._eligible(now, battle_active, own_available):
            return False
        try:
            x, y = point
            if not all(map(math.isfinite, (x, y, issued_s, now))) or issued_s <= self.revoked_s:
                return False
        except (TypeError, ValueError):
            return False
        if not self.valid_endpoint((x, y)):
            return False
        return self.lease.accept((x, y), issued_s, now)

    def current(self, now, *, battle_active, own_available):
        if not self._eligible(now, battle_active, own_available):
            return None
        point = self.lease.current(now)
        return point if point is not None and self.valid_endpoint(point) else None
