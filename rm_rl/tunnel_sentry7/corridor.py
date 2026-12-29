"""Point geometry in canonical metres. Goal validity does not imply path clearance."""
import math
import numpy as np


def corridor_blocked(origin, goal, obstacles, clearance):
    """Whether any obstacle centre is within clearance of the closed segment."""
    if clearance < 0:
        raise ValueError("negative clearance")
    start = np.asarray(origin, dtype=float)
    delta = np.asarray(goal, dtype=float) - start
    offsets = np.asarray(obstacles, dtype=float).reshape(-1, 2) - start
    length_sq = delta @ delta
    if length_sq:
        t = np.clip(offsets @ delta / length_sq, 0., 1.)
        offsets -= t[:, None] * delta
    return bool((np.linalg.norm(offsets, axis=1) <= clearance).any())


def alternate_route(origin, goal, waypoints, obstacles, clearance):
    """Shortest clear two-segment route via one supplied waypoint, or None."""
    clear = [p for p in waypoints
             if not corridor_blocked(origin, p, obstacles, clearance)
             and not corridor_blocked(p, goal, obstacles, clearance)]
    def length(p):
        return np.linalg.norm(np.subtract(p, origin)) + np.linalg.norm(np.subtract(goal, p))
    return min(clear, key=length, default=None)


def project_multi_route_goal(origin, raw_goal, planner=None, *, keep_central_deck=True):
    """Project a goal outside the closed pillar rectangle, or use legacy wing routing."""
    x, y = np.clip(np.asarray(raw_goal, dtype=float), [1.1, .7], [26.9, 14.3])
    if not np.isfinite([x, y]).all():
        raise ValueError("nonfinite goal")
    out = np.array([x, y], dtype=np.float32)
    if not keep_central_deck:
        if 11.2 <= x <= 16.8 and 5.2 <= y <= 9.8:
            upper = y >= 7.5 or (origin is not None and origin[1] >= 8.8 and y >= 6.4)
            out[1] = 12.6 if upper else 3.2
    elif 13 <= out[0] <= 15 and 6.5 <= out[1] <= 8.5:
        # Nearest face, with a small margin to stay outside after float32 conversion.
        options = [(12.95, y), (15.05, y), (x, 6.45), (x, 8.55)]
        out = np.asarray(min(options, key=lambda p: np.linalg.norm(out - p)), dtype=np.float32)
    if planner is None or planner.safe.valid(out):
        return out
    points = np.asarray(planner.points, dtype=float).reshape(-1, 2)
    for idx in np.argsort(((points - out) ** 2).sum(1), kind="stable"):
        point = points[idx].astype(np.float32)
        if keep_central_deck:
            px, py = point
            if not (np.float32(1.1) <= px <= np.float32(26.9) and np.float32(.7) <= py <= np.float32(14.3)):
                continue
            if 13 <= px <= 15 and 6.5 <= py <= 8.5:
                continue
            if not planner.safe.valid(point):
                continue
        return point
    raise ValueError("planner has no valid goal")


def project_deck_goal(origin, raw_goal, planner, *, scoped=False):
    """Shared training/eval projection. Test the corrected endpoint, not the latent goal."""
    goal = project_multi_route_goal(origin, raw_goal, planner, keep_central_deck=True)
    if origin is None or planner is None:
        return goal

    def central(point):
        return np.float32(11.2) <= np.float32(point[0]) <= np.float32(16.8) and (
            np.float32(5.2) <= np.float32(point[1]) <= np.float32(9.8))

    if scoped and not (central(origin) or central(goal)):
        return goal
    if math.dist(origin, goal) > 2.2 and not planner.segment(origin, goal):
        wp = planner.waypoint(origin, goal, lookahead=3.6)
        if wp is not None:
            return np.asarray(wp, dtype=np.float32)
    return goal
