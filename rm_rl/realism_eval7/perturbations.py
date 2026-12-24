"""Decision-level Sim2Real actuation perturbations for the controlled sentry chassis."""
from __future__ import annotations

import math
from typing import Any
import numpy as np


class SentryChassisPerturbation:
    """Injects realistic lower-level chassis execution non-idealities on own slot 7:
    - speed_scale: power/traction speed damping (e.g. 0.82x)
    - lag_alpha: first-order exponential velocity lag simulating inertia & controller delay
    - yaw_bias_rad: slight wheel-slip heading bias + zero-mean deterministic jitter
    """

    def __init__(
        self,
        side: str,
        seed: int,
        speed_scale: float = 0.82,
        lag_alpha: float = 0.55,
        yaw_bias_rad: float = 0.075,
        jitter_rad: float = 0.035,
    ):
        self.side = side
        self.rng = np.random.default_rng(seed + 7919)
        self.speed_scale = float(speed_scale)
        self.lag_alpha = float(lag_alpha)
        sign = 1.0 if (seed % 2 == 0) else -1.0
        self.yaw_bias_rad = sign * float(yaw_bias_rad)
        self.jitter_rad = float(jitter_rad)
        self.prev_move = (0.0, 0.0)
        self.perturbed_ticks = 0

    def wrap_drive(self, original_drive):
        def perturbed_drive(robot: dict[str, Any], goal, obs, memory, tolerance: float = 0.35):
            fields = original_drive(robot, goal, obs, memory, tolerance)
            if robot.get("team") != self.side or int(robot.get("slot", -1)) != 7:
                return fields
            move = fields.get("move")
            if not move:
                self.prev_move = (0.0, 0.0)
                return fields
            mx, my = float(move[0]), float(move[1])
            mag = math.hypot(mx, my)
            if mag < 1e-4:
                self.prev_move = (0.0, 0.0)
                return fields

            # Rotate by slight wheel-slip bias + micro-jitter and scale speed
            theta = self.yaw_bias_rad + float(self.rng.uniform(-self.jitter_rad, self.jitter_rad))
            c, s = math.cos(theta), math.sin(theta)
            rx = (c * mx - s * my) * self.speed_scale
            ry = (s * mx + c * my) * self.speed_scale

            # First-order inertial lag filter
            a = self.lag_alpha
            lx = a * rx + (1.0 - a) * self.prev_move[0]
            ly = a * ry + (1.0 - a) * self.prev_move[1]
            self.prev_move = (lx, ly)
            self.perturbed_ticks += 1
            updated = dict(fields)
            updated["move"] = (lx, ly)
            return updated

        return perturbed_drive
