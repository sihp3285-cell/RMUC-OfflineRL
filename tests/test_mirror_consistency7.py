"""Offline tests only. Mirrored physical inputs are constructed independently."""
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from rm_rl.ally_coord7.features import build_obs374
from rm_rl.continuous.env import Executor
from rm_rl.continuous_scratch.boundary import Boundary, localization
from rm_rl.tunnel_sentry7.env import TunnelAsymmetricArena, project_tunnel_safe_goal
from rm_rl.tunnel_sentry7.native_router import NativeDualRouter
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter, MESSAGES
from scripts.arena.eval_tunnel_sentry7 import build_eval_specs, _project_deck_open, DEFAULT_SEED_BASE


class Schedule(unittest.TestCase):
    def test_full(self):
        root = Path(__file__).resolve().parents[1]
        for version, n in ((2, 26), (3, 32)):
            pool = json.loads((root / f"configs/league/pool_2773_v{version}.json").read_bytes())
            roster = [a["id"] for a in pool["teammates"]]
            for seed in (DEFAULT_SEED_BASE, DEFAULT_SEED_BASE+80, 29171000, 29171001):
                rows = build_eval_specs(pool, "full", seed)
                self.assertEqual(rows, build_eval_specs(pool, "full52", seed))
                if seed != DEFAULT_SEED_BASE:
                    legacy = {DEFAULT_SEED_BASE + i*101 for i in range(2*n)}
                    self.assertTrue(legacy.isdisjoint(s["seed"] for s in rows))
                self.assertEqual(len({s["seed"] for s in rows}), 2*n)
                self.assertEqual({s["opponent"] for s in rows}, {p["id"] for p in pool["opponents"]})
                for a, b in zip(rows[::2], rows[1::2]):
                    self.assertEqual({a["side"], b["side"]}, {"red", "blue"})
                    for key in ("opponent", "teammate", "link", "suite", "chassis_perturb"):
                        self.assertEqual(a[key], b[key])
                for side in ("red", "blue"):
                    subset = [s for s in rows if s["side"] == side]
                    self.assertEqual(sum(s["seed"] % 2 for s in subset), n//2)
                    self.assertEqual({s["teammate"] for s in subset}, set(roster))
                    if n == 32:
                        counts = Counter((s["teammate"], s["seed"]%2) for s in subset)
                        self.assertEqual(counts, Counter({(a,k):2 for a in roster for k in (0,1)}))


def frame(side, x, y):
    f = dict(season=2027, arena={"name":"rmuc2027"}, robots=[], time=0, remaining=400,
             positions={}, teams={}, bases={}, outposts={})
    for own in (True, False):
        team = side if own else ("blue" if side=="red" else "red")
        f["teams"][team] = dict(attack_damage=50*own, control=10*own, fortress_ammo=0)
        for key in ("base", "outpost"):
            f[key+"s"][team] = dict(hp=500+100*own)
            f["positions"][team+"_"+key] = dict(controller=team, control="full")
        for slot in (1,3,4,7):
            u,v = ((x,y) if slot==7 else (slot,slot+1)) if own else (24,slot)
            if side=="blue":
                u,v = 28-u,15-v
            f["robots"].append(dict(team=team, slot=slot, x=u, y=v, hp=400, max_hp=400,
                alive=True, ammo=80, level=1, cooling_rate=1, max_heat=100, heat=0,
                buffer_energy_j=10, cooling_bonus=0, defense_buff=0, vulnerability=0,
                attack_multiplier=1, invulnerable=False, weak=False, posture="move"))
    return f


def replay(side):
    adapter = ProtocolAdapter(team=side)
    env = object.__new__(TunnelAsymmetricArena)
    env.side, env.last_active, env.command = side, False, Boundary({}, {})
    def controller(fn):
        return SimpleNamespace(mode="chase", predict=lambda e,r,d: fn(
            localization(r["obs"]), [14.,7.], None))
    router = NativeDualRouter(controller(project_tunnel_safe_goal), controller(_project_deck_open))
    with patch("rm_rl.continuous.env.StrategyRunner"), patch("rm_rl.continuous.env.install_goal_resolver") as install:
        executor = Executor(None, None, side)
        resolve = install.call_args.args[1]
    for t,x,y in [(20,3,5),(25,4,4),(35,4,4),(48,4,4)]:
        env.frame = frame(side,x,y)
        env.frame["time"] = t
        for cmd, (_,_,route) in MESSAGES.items():
            adapter.input.ingest(cmd, adapter.payload(env.frame,cmd), t,t,route)
        env.features = adapter.input.vector(t)
        row = env.observation()
        executor.goal = router.predict(env,row)
        yield (build_obs374(row["obs"]), row["privileged"], router.audit(), resolve({},None,None))


class Mirror(unittest.TestCase):
    def test_protocol_to_physical_goal(self):
        red,blue = list(replay("red")),list(replay("blue"))
        for a,b in zip(red,blue):
            np.testing.assert_allclose(a[0],b[0],atol=1e-6)
            np.testing.assert_allclose(a[1],b[1],atol=1e-6)
            self.assertEqual(a[2],b[2])
            np.testing.assert_allclose(np.add(a[3],b[3]), [28,15], atol=1e-6)
        self.assertEqual(red[-1][2]["native_router"]["triggers"], {"stall":1})
        np.testing.assert_allclose(red[1][0][330:332], [.2, -.2], atol=1e-6)
