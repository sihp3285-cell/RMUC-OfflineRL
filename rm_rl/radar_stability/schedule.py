"""Open the first decision once official match and localization data arrive."""
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import value


class DecisionSchedule:
    def __init__(self, optional_field_wait_s=.2):
        self.optional_field_wait_s = optional_field_wait_s
        self.first_critical_s = None
        self.last_decision_s = None

    def due(self, features, now):
        if self.last_decision_s is not None:
            return now - self.last_decision_s >= 1. - 1e-8
        if (value(features, 'remaining_s') is None or localization(features) is None
                or value(features, 'ally.7.alive') == 0):
            self.first_critical_s = None
            return False
        if self.first_critical_s is None:
            self.first_critical_s = now
        return (value(features, 'ally.outpost.ally_control_full') is not None
                or now - self.first_critical_s >= self.optional_field_wait_s - 1e-8)

    def commit(self, now):
        self.last_decision_s = now
