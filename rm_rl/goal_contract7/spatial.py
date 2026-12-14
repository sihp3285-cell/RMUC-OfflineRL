"""Public-map spatial operations used by the coordinate-only controller."""
import math

import numpy as np


def contains(point, zone):
    vertices = zone.get('polygon')
    if not vertices:
        return math.dist(point, (zone['x'], zone['y'])) <= zone['radius']

    x, y = point
    inside = False
    for start, end in zip(vertices, (*vertices[1:], vertices[0])):
        x0, y0 = start
        x1, y1 = end
        cross = (x - x0) * (y1 - y0) - (y - y0) * (x1 - x0)
        if (abs(cross) < 1e-8 and min(x0, x1) - 1e-8 <= x <= max(x0, x1) + 1e-8
                and min(y0, y1) - 1e-8 <= y <= max(y0, y1) + 1e-8):
            return True
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            inside = not inside
    return inside


def closest_boundary(point, zone):
    vertices = np.asarray(zone['polygon'], float)
    ends = np.roll(vertices, -1, axis=0)
    edges = ends - vertices
    fractions = np.clip(((np.asarray(point) - vertices) * edges).sum(1)
                        / np.maximum((edges * edges).sum(1), 1e-8), 0, 1)
    candidates = vertices + fractions[:, None] * edges
    return candidates[np.argmin(((candidates - point) ** 2).sum(1))]


def interior_goal(point, zone, guard):
    vertices = np.asarray(zone['polygon'])
    center = vertices.mean(0)
    entry = closest_boundary(point, zone)
    candidates = [entry + .6 * (center - entry) / max(.6, np.linalg.norm(center - entry)), center]
    low, high = vertices.min(0), vertices.max(0)
    for x in np.linspace(low[0] + .2, high[0] - .2, 12):
        for y in np.linspace(low[1] + .2, high[1] - .2, 12):
            candidates.append(np.array([x, y]))
    legal = [p for p in candidates if contains(p, zone) and guard.valid(p)
             and np.linalg.norm(closest_boundary(p, zone) - p) > .12]
    if not legal:
        raise RuntimeError('No reachable legal polygon interior candidate')
    return min(legal, key=lambda p: np.linalg.norm(p - point)).astype(np.float32)
