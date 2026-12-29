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

    def _post_exit(self, origin, post, walls):
        """Move away from the pedestal along the deck, never across its centre."""
        radial = np.asarray(origin) - post
        if not .27 <= np.linalg.norm(radial) <= .75:
            return None
        guard = DestinationGuard(self.guard, 0.)
        boxes = []
        for i, box in enumerate(guard.boxes):
            x, y, w, h, c, s = box
            if i >= len(walls) and math.dist((x, y), post) < .001:
                continue  # exact outward projection below
            if i < len(walls) and walls[i].get("id","").startswith("central_") and walls[i]["kind"] == "terrain_edge":
                # Keep centre on the deck side even if the outer wheel starts over the lip.
                w, h = w-self.guard.margin+.04, h-self.guard.margin+.04
            boxes.append((x,y,w,h,c,s))
        guard.boxes = boxes
        # Prefer a tangent along the kerb over cutting back toward the pedestal.
        outward = radial[1] * (post[1]-7.5) > 0
        direction = math.copysign(1., radial[1] or 7.5-post[1])
        for dx in (0, .1, -.1, .2, -.2, .3, -.3):
            for d in (.9, 1.2, 1.5, 1.8, 2.):
                q = np.asarray([origin[0]+dx, origin[1]+direction*d], np.float32)
                if np.dot(q-origin, radial) < 0 or not self.safe.valid(q):
                    continue
                pts = np.linspace(origin, q, 41)
                if not all(guard.valid(v) for v in pts):
                    continue
                heights = [self.guard.height(v) for v in pts]
                if min(heights) >= (.19 if outward else .29) and max(abs(np.diff(heights))) <= .13 and self.nearest(q) is not None:
                    return q
        return None

    def edge_exit(self, origin):
        """Short outward-only connection from a v4 exclusion margin."""
        arena = self.guard.arena
        if (self.body != 2773 or arena.get("layout_revision") != "chapter4-2027-v4"
                or near_any_tunnel(*origin, tunnel_roof_centers(arena), margin=1.6) and min(math.dist(origin, v) for v in arena["outposts"].values()) > .75):
            return None
        walls = [w for w in arena["obstacles"] if "roof" not in w.get("id", "")]
        walls += [w for w in arena["forbidden"] if w["kind"] in
                  ("base", "pad", "highway", "dart_station") or w.get("owner") not in (None, "red")]
        guard = DestinationGuard(self.guard, 0.)
        for post in arena["outposts"].values():
            if math.dist(origin, post) <= .75:
                return self._post_exit(origin, post, walls)
        normals = []
        keep = []
        for i, box in enumerate(guard.boxes):
            x, y, w, h, c, s = box
            axes = np.array([[c, s], [-s, c]])
            uv = axes @ (np.asarray(origin) - (x, y))
            gap = abs(uv) - (w, h)
            j = int(np.argmax(gap))
            if gap[j] > 0:
                keep.append(box)
                continue
            if (i >= len(walls) or gap[j] < -self.guard.margin-.04 or
                    (walls[i]["kind"] != "base" and not walls[i].get("id", "").endswith("_road_kerb"))):
                return None
            normals.append(axes[j] * np.sign(uv[j]))
        if not normals:
            # Centre on the raised road, lateral probe beyond its lip. Move
            # parallel to the height gradient only along a level segment.
            if not self.safe.valid(origin) or self.nearest(origin) is not None:
                return None
            for sign in (1, -1):
                q = np.asarray(origin, np.float32) + np.array([0, .30*sign], np.float32)
                if (self.safe.valid(q) and self.segment(origin, q)
                        and self.nearest(q) is not None):
                    return q
            return None
        # Positive projection on each initial face prevents crossing through it.
        guard.boxes = keep
        for normal in normals:
            for d in (.65, .85, 1.05, 1.25):
                q = np.asarray(origin + normal*d, np.float32)
                if (all(np.dot(q-origin, n) > .4 for n in normals)
                        and self.safe.valid(q) and self.segment(origin, q, clearance=guard)
                        and self.nearest(q) is not None):
                    return q
        return None

    def folded_exit(self, origin, target):
        """Connect a folded chassis to a normal grid point, never bypass walls."""
        arena = self.guard.arena
        if (self.body != 2773 or arena.get("layout_revision") != "chapter4-2027-v4"
                or not near_any_tunnel(*origin, tunnel_roof_centers(arena), margin=1.6)):
            return None
        clearance = DestinationGuard(self.guard, 0.)
        centre = 1.525 if origin[1] < 7.5 else 13.475
        peeling = 0
        walls = (w for w in arena["obstacles"] if "roof" not in w.get("id", ""))
        for i, wall in enumerate(walls):
            # 0.33 m covers the half diagonal of the 0.46 x 0.44 m chassis.
            if "_tunnel_side" in wall["id"]:
                pad = .33
            elif wall["kind"] == "terrain_edge":
                pad = .25
            else:
                continue
            x, y, w, h, c, s = clearance.boxes[i]
            hw, hh = w-self.guard.margin, h-self.guard.margin
            if "_tunnel_side" in wall["id"] and abs(s) < 1e-8:
                # Only the long face already touching the inflated footprint.
                # Signed separation is affine along the straight connector:
                # a centreline endpoint beyond the pad guarantees monotone exit.
                dy = origin[1] - y
                if abs(origin[0]-x) <= hw and .24 <= abs(dy)-hh <= pad:
                    if math.copysign(1., dy) * (centre-y) <= hh+pad:
                        return None
                    peeling = math.copysign(1., dy)
                    clearance.boxes[i] = (x, y, hw+pad, hh+.24-1e-9, c, s)
                    continue
            clearance.boxes[i] = (x, y, hw+pad, hh+pad, c, s)
        # Scan along the corridor at current y and the v4 mirrored lane centres.
        xs = np.arange(max(.6, origin[0]-3.6), min(27.5, origin[0]+3.61), .2)
        ys = (centre,) if peeling else (origin[1], centre)
        points = np.array([(x, y) for x in xs for y in ys], dtype=np.float32)
        points = points[[self.safe.valid(q) for q in points]]
        if not len(points):
            return None
        delta = points - origin
        dist = np.linalg.norm(delta, axis=1)
        ids = np.flatnonzero((dist > .4) & (dist <= 3.6) & (abs(delta[:, 1]) <= .6))
        for i in sorted(ids, key=lambda i: math.dist(target, points[i]) + dist[i]):
            q = points[i]
            if self.segment(origin, q, clearance=clearance, peeling=peeling) and self.route(q, target) is not None:
                return q.astype(np.float32)
        return None

    def segment(self, a, b, escape: bool = False, *, clearance=None, peeling=0) -> bool:
        delta = np.asarray(b) - a
        length = float(np.linalg.norm(delta))
        side_vec = np.array([-delta[1], delta[0]]) / max(length, 1e-8) * 0.30
        pts = np.linspace(a, b, max(2, int(length / 0.12) + 2))
        h = None
        for i, p in enumerate(pts):
            if not (clearance or self.safe).valid(p):
                if not escape or i == len(pts) - 1 or self.safe.valid(a):
                    return False
                if not self.guard.valid(p):
                    from rm_rl.continuous.control import MapGuard

                    if not MapGuard(self.guard.arena, margin=0.10).valid(p):
                        return False
            # The outer 30cm probe can sample the adjacent raised lane.
            # Bound only the wall-facing probe by chassis half-width plus 2cm.
            offsets = (np.zeros(2), side_vec, -side_vec)
            nh = np.array([self.guard.height(p + (v * .8 if peeling * v[1] < 0 else v))
                           for v in offsets])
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


_RELIEF = "_tunnel_motion_7"


def _relief_vector(arena, robot):
    """Use physical coordinates. Only intervene on bumps or beside a tunnel post."""
    x, y = robot["x"], robot["y"]
    for t in arena.get("terrain", ()):
        if t.get("kind") != "bumps":
            continue
        if not (t["x"] <= x <= t["x"] + t["w"] and t["y"] <= y <= t["y"] + t["h"]):
            continue
        if robot.get("heading") is None:
            return None
        dx, dy = math.cos(robot["heading"]), math.sin(robot["heading"])
        # Prefer clearance from the wall. Break ties towards the nearer exit.
        def score(sign):
            px, py = x + sign*dx, y + sign*dy
            clearance = min(px, 28-px, py, 15-py)
            depth = min(px-t["x"], t["x"]+t["w"]-px, py-t["y"], t["y"]+t["h"]-py)
            return round(clearance, 6), -round(depth, 6)

        sign = max((1, -1), key=score)
        return "bumps", (sign*dx, sign*dy)

    nearest = .85
    result = None
    for post in arena.get("obstacles", ()):
        if "_tunnel_post" not in post.get("id", ""):
            continue
        dx = x - (post["x"] + post["w"]/2)
        dy = y - (post["y"] + post["h"]/2)
        distance = math.hypot(dx, dy)
        if 1e-6 < distance < nearest:
            nearest = distance
            result = "post", (.8*dx/distance, .8*dy/distance)
    return result


def _clear_of_roofs(pos, roofs, robot):
    # Fail closed without map data. Use the rotated roof envelope and body margin.
    margin = max(.30, float(robot.get("radius", .30))) + .01
    return bool(roofs) and not near_any_tunnel(*pos, roofs, margin=margin)


def _relieve_stall(robot, goal, obs, memory, fields, tolerance, roofs):
    """Require sustained movement requests with no progress. Hold one bounded pulse."""
    pos = (robot["x"], robot["y"])
    now = obs["time"]
    if (goal is None or math.dist(pos, goal) <= max(1., tolerance)
            or not robot.get("alive", True) or fields.get("brake")
            or math.hypot(*fields.get("move", (0., 0.))) < .01):
        memory.pop(_RELIEF, None)
        return fields
    state = memory.get(_RELIEF)
    if not state or not 0 < now-state["last"] <= .5:
        memory[_RELIEF] = dict(anchor=pos, since=now, last=now)
        return fields
    state["last"] = now
    if "until" not in state:
        if math.dist(pos, state["anchor"]) > .1:
            state.clear()
            state.update(anchor=pos, since=now, last=now)
            return fields
        if now-state["since"] < 3.:
            return fields
        relief = _relief_vector(obs["arena"], robot)
        if relief is None:
            return fields
        kind, move = relief
        retry = state.get("failed") == kind
        duration = 1.
        if retry and kind == "bumps":
            # Alternate around the inward wall normal, independent of heading drift.
            previous = state.get("diagonal")
            if previous is None:
                dx, dy = move
                sign = 1 if (7.5-pos[1])*dx >= 0 else -1
                move = ((dx-sign*dy)/math.sqrt(2), (dy+sign*dx)/math.sqrt(2))
            else:
                move = (-previous[0], previous[1])
            state["diagonal"] = move
            duration = 1.5
        elif retry and kind == "post" and _clear_of_roofs(pos, roofs, robot):
            inward = (0., -1. if pos[1] > 7.5 else 1.)
            if all(_clear_of_roofs((pos[0], pos[1]+i*.1*inward[1]), roofs, robot)
                   for i in range(1, 13)):
                kind, move, duration = "unfold", inward, 1.8
        state.update(kind=kind, move=move, start=pos, until=now+duration)
    progress = math.dist(pos, state["start"])
    if now >= state["until"] or progress >= (1. if state["kind"] == "unfold" else .65):
        memory.pop(_RELIEF, None)
        if progress <= .1 and state["kind"] != "unfold":
            memory[_RELIEF] = dict(anchor=pos, since=now, last=now, failed=state["kind"],
                                   diagonal=state.get("diagonal"))
        return fields
    override = dict(fields, move=state["move"])
    if state["kind"] == "bumps":
        dx, dy = state["move"]
        override["heading"] = math.atan2(dy, dx) if state.get("diagonal") else robot["heading"]
        override.pop("power", None)
    else:
        if state["kind"] == "unfold":
            override["transform"] = False
        override["power"] = 200
    return override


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

        arrival = tolerance
        tolerance = min(tolerance, 0.08)
        if not robot.get("transform_allowed", False):
            memory.pop(_RELIEF, None)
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
        pulse = memory.get(_RELIEF, {})
        if pulse.get("kind") == "unfold":
            # Recheck every tick before bypassing the ordinary fold wait.
            now = obs["time"]
            if (0 < now-pulse["last"] <= .5 and now < pulse["until"]
                    and robot.get("alive", True) and goal is not None
                    and math.dist((rx, ry), goal) > max(1., arrival)
                    and math.dist((rx, ry), pulse["start"]) < 1.
                    and _clear_of_roofs((rx, ry), roofs, robot)):
                pulse["last"] = now
                return dict(move=pulse["move"], transform=False, power=200)
            memory.pop(_RELIEF, None)

        if need_fold and prog < 0.99:
            memory.pop(_RELIEF, None)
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
        return _relieve_stall(robot, goal, obs, memory, fields, arrival, roofs)

    executor_module.drive = tunnel_drive
