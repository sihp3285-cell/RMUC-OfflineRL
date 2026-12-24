"""Extract real human team macro-trajectories from RMUC 2026 regional SQLite logs."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sqlite3
from typing import Any

from rm_rl.continuous.control import MapGuard
from rm_rl.continuous_tasks.common import ROOT, write

DEFAULT_SQLITE = ROOT / "dataset/rmuc_2026_region_dataset.sqlite"
# 【东部赛区】第78场 第2局: 中国石油大学（华东） vs 哈尔滨工业大学（深圳）, full 420s high-mobility win
DEFAULT_GAME_ID = 1779630576623

ROLE_TO_SLOT = {
    "英雄": "1",
    "步兵3": "3",
    "步兵4": "4",
    "哨兵": "7",
}

FALLBACK_CANONICAL = {
    "1": (5.2, 6.5),
    "3": (8.5, 9.5),
    "4": (8.5, 5.5),
    "7": (5.5, 8.0),
}


def snap_to_valid(guard: MapGuard, x: float, y: float, fallback: tuple[float, float]) -> tuple[float, float]:
    """Project a 2026 canonical coordinate onto the nearest walkable 2027 field point."""
    cx = min(max(float(x), 0.6), 27.4)
    cy = min(max(float(y), 0.6), 14.4)
    if guard.valid((cx, cy)):
        return (round(cx, 3), round(cy, 3))
    for radius in (0.35, 0.7, 1.1, 1.6, 2.2, 3.0):
        steps = max(12, int(radius * 16))
        for k in range(steps):
            ang = 2.0 * math.pi * k / steps
            px = min(max(cx + radius * math.cos(ang), 0.6), 27.4)
            py = min(max(cy + radius * math.sin(ang), 0.6), 14.4)
            if guard.valid((px, py)):
                return (round(px, 3), round(py, 3))
    return fallback


def extract_shadow_trace(
    arena: dict[str, Any],
    out_path: Path,
    sqlite_path: Path = DEFAULT_SQLITE,
    game_id: int = DEFAULT_GAME_ID,
    team_side: str | None = None,
) -> dict[str, Any]:
    """Extract per-second canonical team waypoints for slots 1, 3, 4, 7 from a real 2026 match."""
    if not sqlite_path.exists():
        raise FileNotFoundError(f"Missing RMUC 2026 SQLite dataset: {sqlite_path}")

    guard = MapGuard(arena, margin=0.38)
    conn = sqlite3.connect(str(sqlite_path))
    try:
        cur = conn.cursor()
        meta = cur.execute(
            "SELECT game_id, 赛程, 局号, 红方学校, 蓝方学校, 胜方, 时长秒 FROM matches WHERE game_id=?",
            (game_id,),
        ).fetchone()
        if meta is None:
            raise ValueError(f"game_id={game_id} not found in {sqlite_path}")
        _, label, round_no, red_school, blue_school, winner, duration_s = meta
        chosen_camp = team_side or (winner if winner in ("红", "蓝") else "红")
        school = red_school if chosen_camp == "红" else blue_school
        opp_school = blue_school if chosen_camp == "红" else red_school

        rows = cur.execute(
            """
            SELECT 时刻秒, 机器人类型, x, y, 当前血量
            FROM timeseries
            WHERE game_id=? AND 阵营=? AND 机器人类型 IN ('英雄', '步兵3', '步兵4', '哨兵')
            ORDER BY 时刻秒 ASC
            """,
            (game_id, chosen_camp),
        ).fetchall()
    finally:
        conn.close()

    max_sec = max(420, int(duration_s or 420))
    raw_by_slot: dict[str, dict[int, tuple[float, float]]] = {s: {} for s in ("1", "3", "4", "7")}
    for sec, role, x, y, hp in rows:
        slot = ROLE_TO_SLOT.get(role)
        if slot is None or x is None or y is None or (hp is not None and hp <= 0):
            continue
        t = int(round(float(sec)))
        if t < 0 or t > max_sec + 5:
            continue
        # Convert to canonical own-team frame (own base on left x~0..4, enemy on right x~24..28)
        if chosen_camp == "红":
            cx, cy = float(x), float(y)
        else:
            cx, cy = 28.0 - float(x), 15.0 - float(y)
        raw_by_slot[slot][t] = snap_to_valid(guard, cx, cy, FALLBACK_CANONICAL[slot])

    frames: dict[str, list[list[float]]] = {}
    spatial_cells = set()
    for slot, fallback in FALLBACK_CANONICAL.items():
        valid_fb = snap_to_valid(guard, fallback[0], fallback[1], fallback)
        seq: list[list[float]] = []
        last = valid_fb
        for t in range(425):
            if t in raw_by_slot[slot]:
                last = raw_by_slot[slot][t]
            seq.append([last[0], last[1]])
            spatial_cells.add((slot, int(last[0]), int(last[1])))
        frames[slot] = seq

    # Compute a fast digest of the extracted payload for provenance
    payload_digest = hashlib.sha256(repr(frames).encode("utf-8")).hexdigest()
    artifact = {
        "schema": "rmuc2026_shadow_canonical_v1",
        "game_id": int(game_id),
        "match_label": str(label),
        "round": int(round_no),
        "camp": chosen_camp,
        "school": str(school),
        "opponent_school": str(opp_school),
        "duration_s": int(duration_s),
        "unique_slot_metre_cells": len(spatial_cells),
        "frames_sha256": payload_digest,
        "frames": frames,
    }
    write(out_path, artifact)
    return artifact
