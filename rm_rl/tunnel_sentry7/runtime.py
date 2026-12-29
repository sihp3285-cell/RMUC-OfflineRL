"""Isolated runtime loader for `arena_ref/arena-tunnel-sentry-1.0.0/app` (2773 S27-T Folding Omni Sentry)."""
from __future__ import annotations

import os
from pathlib import Path
import sys

from rm_rl.continuous_tasks.common import ROOT

TUNNEL_RUNTIME = (ROOT / "arena_ref/arena-tunnel-sentry-1.0.0/app").resolve()


def setup_tunnel_runtime(c: dict | None = None) -> str:
    """Bind current process strictly to `arena-tunnel-sentry-1.0.0/app` (never mixing runtimes!)."""
    path = str(TUNNEL_RUNTIME if c is None or "app" not in c else Path(c["app"]).resolve())
    if path != str(TUNNEL_RUNTIME):
        raise ValueError(f"Tunnel sentry runs require isolated runtime {TUNNEL_RUNTIME}, got {path}")
    binary = TUNNEL_RUNTIME / "simulation/target/release/rmuc-sim"
    if not binary.is_file():
        raise FileNotFoundError(f"Compiled tunnel simulator binary missing: {binary}")
    os.environ["RMUC_RESOURCE_ROOT"] = path
    os.environ["RMUC_SIM_BINARY"] = str(binary)
    for name in ("sdk", "rmuc_arena.engine", "rmuc_arena.paths"):
        module = sys.modules.get(name)
        if module is not None and not str(Path(module.__file__).resolve()).startswith(path + "/"):
            raise RuntimeError(f"Mixed Arena runtimes in one interpreter ({name} loaded from {module.__file__})")
    for p in (path, str(TUNNEL_RUNTIME / "rmuc_arena")):
        if p not in sys.path:
            sys.path.insert(0, p)
    return path


def reset_tunnel_caches() -> None:
    import sdk

    for name in ("_NAV_GRAPHS", "_NAV_ROUTE_COSTS", "_AIM_CACHE", "_LOB_CACHE"):
        getattr(sdk, name).clear()
