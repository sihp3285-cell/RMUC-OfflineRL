"""Protect the frozen policy at the coordinate output boundary."""
import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.recovery_supervisor7.policy import Controller
from rm_rl.waypoint.protocol27 import FIELD_INDEX, value
from rm_rl.waypoint.radar import GROUND_SLOTS


class LinkReadiness:
    def __init__(self, clock_ttl_s=2.):
        self.clock_ttl_s = clock_ttl_s
        self.last_match_end_s = None
        self.scene_seen = False
        self.was_blind = False
        self.wireless_stamp = None
        self.wireless_confirmations = 0
        self.reason = 'waiting_for_match'

    def update(self, obs, now, active):
        wireless_ready = self._observe_wireless(obs, now)
        if not self._playing(obs, now):
            self.reason = 'match_status_unavailable'
            self.scene_seen = False
            return 'stop'
        self.scene_seen |= value(obs, 'ally.outpost.ally_control_full') is not None
        if not active or localization(obs) is None:
            self.reason = 'own_position_or_availability_unavailable'
            return 'stop'
        if not wireless_ready:
            self.reason = 'enemy_position_unavailable'
            return 'limited'
        if not self.scene_seen:
            self.reason = 'waiting_for_field_state'
            return 'limited'
        if self.was_blind and self.wireless_confirmations < 2:
            self.reason = 'confirming_wireless_return'
            return 'limited'
        self.was_blind = False
        self.reason = 'ready'
        return 'normal'

    def _playing(self, obs, now):
        clock = value(obs, 'remaining_s')
        age = float(obs[3 * FIELD_INDEX['remaining_s'] + 2]) * 5.
        if clock is not None:
            # 0 is a valid rounded value while 0x0001 still reports battle.
            self.last_match_end_s = now - age + clock
            return True
        if (self.last_match_end_s is not None and now < self.last_match_end_s
                and self.clock_ttl_s + 1e-6 < age <= self.clock_ttl_s + 1. + 1e-6):
            return True
        # A fresh 0x0001 with an absent battle clock indicates another phase.
        self.last_match_end_s = None
        return False

    def _observe_wireless(self, obs, now):
        ages = [float(obs[3 * FIELD_INDEX[f'enemy.{slot}.x'] + 2]) * 5 for slot in GROUND_SLOTS
                if value(obs, f'enemy.{slot}.x') is not None and value(obs, f'enemy.{slot}.y') is not None
                and value(obs, f'enemy.{slot}.alive') != 0]
        if not ages:
            self.was_blind = True
            self.wireless_stamp = None
            self.wireless_confirmations = 0
            return False
        stamp = now - min(ages)
        if self.wireless_stamp is None or stamp > self.wireless_stamp + 1e-5:
            self.wireless_stamp = stamp
            self.wireless_confirmations = min(2, self.wireless_confirmations + 1)
        return True


def apply_coordinate(env, features, goal, now):
    """Apply the existing endpoint and route checks, with explicit no-output semantics."""
    if goal is None:
        env.command.filter.current = env.command.filter.pending = None
        env.command.last = dict(reason='radar_has_no_coordinate', raw_invalid=False,
                                unresolved=False, correction_m=0.)
        return None
    return env.command.apply(features, goal, now, env.guard)


class GuardedController(Controller):
    def __init__(self, config, return_enabled=True, route_enabled=False):
        super().__init__(config, return_enabled, route_enabled)
        self.link = LinkReadiness(config['sensor'].get('slow_ttl_s', 2.))
        self.link_mode = 'stop'
        self.output_mode = 'no_coordinate'
        self.last_trusted_chase_s = None

    def predict(self, env, row, defense_goal=None):
        obs = row['obs']
        now = float(env.frame['time'])
        self.link_mode = self.link.update(obs, now, row['decision_active'])
        if self.link_mode == 'stop':
            super().predict(env, {**row, 'decision_active': False}, defense_goal)
            self.previous_driver = None
            self.last_trusted_chase_s = None
            self.output_mode = 'no_coordinate'
            return None

        goal = super().predict(env, row, defense_goal)
        chase = self.action_source == 'chase_network'
        if self.link_mode == 'normal':
            self.last_trusted_chase_s = now if chase else None
            self.output_mode = 'original'
            return goal

        if not chase and self.task.goal is not None and self.task.phase != 'failed':
            self.last_trusted_chase_s = None
            self.output_mode = 'confirmed_task'
            return self._replace_goal(env, self.task.goal)

        # The frozen checker owns the effective route. Reuse its last accepted
        # coordinate for one missed tick only, without extending this window.
        self.previous_driver = None
        current = env.command.filter.current
        rejected = any(env.command.last.get(flag) for flag in ('route_unavailable', 'unresolved', 'task_failed'))
        if (chase and current is not None and not rejected and self.last_trusted_chase_s is not None
                and now - self.last_trusted_chase_s <= 1. + 1e-6):
            self.output_mode = 'bridge_one_tick'
            return current.copy()

        self.last_trusted_chase_s = None
        origin = localization(obs)
        if env.planner.safe.valid(origin):
            self.output_mode = 'hold_position'
            return self._replace_goal(env, origin)
        self.output_mode = 'no_coordinate'
        return None

    @staticmethod
    def _replace_goal(env, point):
        # A communications mode switch cannot inherit a filtered chase endpoint.
        env.command.filter.current = env.command.filter.pending = None
        return np.asarray(point, np.float32)

    def audit(self):
        return {**super().audit(), 'link_mode': self.link_mode,
                'link_reason': self.link.reason, 'coordinate_mode': self.output_mode,
                'wireless_confirmations': self.link.wireless_confirmations}
