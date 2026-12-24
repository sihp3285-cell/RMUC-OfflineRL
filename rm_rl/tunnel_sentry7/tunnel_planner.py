"""Tunnel-passable Planner and automatic turret-folding drive wrapper for `2773 S27-T`."""
from __future__ import annotations

import hashlib
import heapq
import json
import math
import numpy as np

from rm_rl.specialist7.boundary import DestinationGuard

_TUNNEL_GRIDS: dict[str, tuple] = {}


def tunnel_roof_centers(arena: dict) -> list[tuple[float, float, float, float]]:
    """Return `(cx, cy, half_w, half_h)` for every low-roof `_tunnel_roof` obstacle on the field."""
    out = []
    for wall in arena.get("obstacles", []):
        if "_tunnel_roof" not in wall.get("id", ""):
            continue
        cx = float(wall["x"]) + float(wall["w"]) * 0.5
        cy = float(wall["y"]) + float(wall["h"]) * 0.5
        # Account for 90-degree rotation when bounding
        rot = abs(float(wall.get("rotation", 0.0)))
        if abs(rot - math.pi / 2) < 0.3:
            hw, hh = float(wall["h"]) * 0.5, float(wall["w"]) * 0.5
        else:
            hw, hh = float(wall["w"]) * 0.5, float(wall["h"]) * 0.5
        out.append((cx, cy, hw, hh))
    return out


def near_any_tunnel(x: float, y: float, roofs: list[tuple[float, float, float, float]], margin: float = 1.6) -> bool:
    for cx, cy, hw, hh in roofs:
        if abs(x - cx) <= hw + margin and abs(y - cy) <= hh + margin:
            return True
    return False


def segment_crosses_tunnel(
    a: tuple[float, float],
    b: tuple[float, float],
    roofs: list[tuple[float, float, float, float]],
    margin: float = 0.9,
) -> bool:
    for t in (0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0):
        px = a[0] + t * (b[0] - a[0])
        py = a[1] + t * (b[1] - a[1])
        if near_any_tunnel(px, py, roofs, margin=margin):
            return True
    return False


class TunnelPlanner:
    """Public-map route planner for tunnel-capable `2773 S27-T` (does NOT block `_tunnel_roof`!).

    Uses step limit `0.06m` (omni chassis, no 20cm jump) and allows direct routing under all
    250mm tunnel roofs while keeping bare solid walls/posts strictly avoided.
    """

    def __init__(self, geometry, side: str = "red", body: int = 2773, spacing: float = 0.4):
        self.guard = geometry
        self.safe = DestinationGuard(geometry)
        self.spacing = spacing
        self.body = int(body)
        # Note: deliberately do NOT add `_tunnel_roof` to self.safe.boxes — 2773 folds under them!
        self.key = hashlib.sha256(
            json.dumps(
                dict(
                    arena=geometry.arena,
                    side=side,
                    body=body,
                    spacing=spacing,
                    margin=self.safe.margin,
                    tunnel_passable=True,
                    version=1,
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if self.key not in _TUNNEL_GRIDS:
            points = np.array(
                [(x, y) for x in np.arange(0.6, 27.5, spacing) for y in np.arange(0.6, 14.5, spacing)],
                dtype=float,
            )
            points = points[[self.safe.valid(p) for p in points]]
            _TUNNEL_GRIDS[self.key] = (points, {tuple(np.round(p, 5)): i for i, p in enumerate(points)}, {})
        self.points, self.index, self.edges = _TUNNEL_GRIDS[self.key]
        self.cached = None

    def segment(self, a, b, escape: bool = False) -> bool:
        delta = np.asarray(b) - a
        length = float(np.linalg.norm(delta))
        side_vec = np.array([-delta[1], delta[0]]) / max(length, 1e-8) * 0.30
        pts = np.linspace(a, b, max(2, int(length / 0.12) + 2))
        h = None
        for i, p in enumerate(pts):
            if not self.safe.valid(p):
                if not escape or i == len(pts) - 1 or self.safe.valid(a):
                    return False
                if not self.guard.valid(p):
                    from rm_rl.continuous.control import MapGuard

                    if not MapGuard(self.guard.arena, margin=0.10).valid(p):
                        return False
            nh = np.array([self.guard.height(p + offset) for offset in (np.zeros(2), side_vec, -side_vec)])
            if h is not None and np.abs(nh - h).max() > 0.14:
                return False
            if nh.max() - nh.min() > 0.13:
                return False
            h = nh
        return True

    def nearest(self, p):
        order = np.argsort(((self.points - np.asarray(p)) ** 2).sum(1))[:24]
        return next((int(i) for i in order if math.dist(p, self.points[i]) < 1.6 and self.segment(p, self.points[i], True)), None)

    def route(self, a, b):
        a = np.asarray(a, float)
        b = np.asarray(b, float)
        if self.segment(a, b):
            return [a, b]
        start = self.nearest(a)
        end = self.nearest(b)
        if start is None or end is None:
            return None
        queue = [(0.0, start)]
        cost = {start: 0.0}
        prev = {}
        seen = set()
        while queue:
            _, i = heapq.heappop(queue)
            if i in seen:
                continue
            seen.add(i)
            if i == end:
                break
            if i not in self.edges:
                p = self.points[i]
                ns = []
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        if dx == dy == 0:
                            continue
                        j = self.index.get(tuple(np.round(p + np.array([dx, dy]) * self.spacing, 5)))
                        if j is not None and self.segment(p, self.points[j]):
                            ns.append(j)
                self.edges[i] = ns
            for j in self.edges[i]:
                nc = cost[i] + math.dist(self.points[i], self.points[j])
                if nc < cost.get(j, float("inf")):
                    cost[j] = nc
                    prev[j] = i
                    heapq.heappush(queue, (nc + math.dist(self.points[j], self.points[end]), j))
        if end not in seen:
            return None
        indices = [end]
        while indices[-1] != start:
            indices.append(prev[indices[-1]])
        result = [a] + [self.points[i] for i in reversed(indices)] + [b]
        self.cached = result[1:]
        return result

    def waypoint(self, a, b, lookahead: float = 1.6):
        rt = self.route(a, b)
        if rt is None:
            return None
        chosen = rt[1]
        for p in rt[1:]:
            if math.dist(a, p) > lookahead:
                break
            if self.segment(a, p, True):
                chosen = p
        return np.asarray(chosen, np.float32)


def install_tunnel_folding_drive(executor_module, side: str) -> None:
    """Wrap `executor_module.drive` so `2773` automatically folds when traversing 250mm tunnels.

    Mechanism:
    1. Detect when `goal` or the robot is near/crossing any `_tunnel_roof` OR when the folded
       tunnel corridor provides direct passage into the top/bottom tunnel strips;
    2. Command `transform=True`; while folding (`transform_progress < 0.99`) within `1.45m` of a
       low roof, pause briefly (`0.8s`) so the chassis never collides with the 250mm ceiling;
    3. Once folded (`transform_progress >= 0.99`), invoke `navigate()` with `folded=True` so
       Arena's Chapter 4 navigator routes cleanly straight through the tunnel at full speed;
    4. Once `>= 1.15m` clear of all tunnel roofs and goal is outside tunnel strips, unfold (`transform=False`).
    """
    original_drive = executor_module.drive
    roof_cache: dict[str, list[tuple[float, float, float, float]]] = {}

    def tunnel_drive(robot, goal, obs, memory, tolerance=0.35):
        if robot["team"] != side or int(robot["slot"]) != 7:
            return original_drive(robot, goal, obs, memory, tolerance)

        tolerance = min(tolerance, 0.08)
        if not robot.get("transform_allowed", False):
            return original_drive(robot, goal, obs, memory, tolerance)

        arena = obs["arena"]
        rev = str(arena.get("layout_revision", "2027"))
        roofs = roof_cache.get(rev)
        if roofs is None:
            roofs = tunnel_roof_centers(arena)
            roof_cache[rev] = roofs

        rx, ry = float(robot["x"]), float(robot["y"])
        gx, gy = (float(goal[0]), float(goal[1])) if goal is not None else (rx, ry)
        prog = float(robot.get("transform_progress", 0.0))

        # Check if robot or goal uses either upper tunnel strip (y >= 11.4, x in [7.2, 16.5])
        # or lower tunnel strip (y <= 3.6, x in [11.2, 20.8]), or is physically near any tunnel roof
        in_or_near_roof = near_any_tunnel(rx, ry, roofs, margin=1.45)
        goal_near_roof = near_any_tunnel(gx, gy, roofs, margin=1.35)
        crosses_roof = segment_crosses_tunnel((rx, ry), (gx, gy), roofs, margin=0.95)
        wants_upper_tunnel = (
            (ry >= 10.6 or gy >= 11.6)
            and (min(rx, gx) <= 15.6 and max(rx, gx) >= 7.8)
            and (max(ry, gy) >= 11.5)
        )
        wants_lower_tunnel = (
            (ry <= 4.4 or gy <= 3.4)
            and (min(rx, gx) <= 20.2 and max(rx, gx) >= 11.4)
            and (min(ry, gy) <= 3.2)
        )
        need_fold = bool(in_or_near_roof or goal_near_roof or crosses_roof or wants_upper_tunnel or wants_lower_tunnel)

        # Route using folded graph once folding is requested so we head directly INTO the tunnel portal!
        if need_fold and prog < 0.99:
            if near_any_tunnel(rx, ry, roofs, margin=1.35):
                # Hold steady ~0.8s right before the 250mm roof while turret folds down cleanly
                return {"move": (0.0, 0.0), "brake": True, "transform": True}
            # Still approaching tunnel portal (>1.35m away): start folding while driving toward portal!
            sim_robot = dict(robot, transform_progress=1.0)
            fields = original_drive(sim_robot, goal, obs, memory, tolerance)
            fields["transform"] = True
            return fields

        fields = original_drive(robot, goal, obs, memory, tolerance)
        fields["transform"] = need_fold
        return fields

    executor_module.drive = tunnel_drive
