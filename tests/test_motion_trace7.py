"""Exercise the real step loop with a deterministic, in-memory match."""
import json
import unittest
from collections import Counter
from unittest.mock import Mock, patch

from rm_rl.continuous_tasks import env as base
from rm_rl.tunnel_sentry7.env import TunnelAsymmetricArena


class Match:
    arena = None
    status = "running"

    def __init__(self, end):
        self.end = end
        self.moves = []
        self.samples = []

    def step(self, commands):
        self.moves.append(commands["red"]["7"]["move"][:])
        if len(self.moves) == self.end:
            self.status = "finished"

    def snapshot(self):
        tick = len(self.moves)
        x = sum(v[0] for v in self.moves)
        self.samples.append((tick, x))
        robot = dict(team="red", slot=7, x=x, y=1, hp=1, alive=True, ammo=0, damage=0)
        if tick:
            robot["contact"] = False
        return dict(time=tick / 20, robots=[robot], positions={"red_outpost": {}})


class MotionTrace(unittest.TestCase):
    def run_case(self, end, trace=True, enabled=True):
        env = object.__new__(TunnelAsymmetricArena)
        env.match = Match(end)
        env.frame = env.match.snapshot()
        env.side, env.family = "red", "mock"
        env.c = dict(decision_ticks=4, gamma=1.)
        env.features = [0.] * (3 * len(base.protocol.FIELDS))
        env.sensor = Mock()
        env.sensor.observe.return_value = env.features
        env.audit, env.terms = Mock(), Counter()
        env.steps = env.start = 0
        env.horizon = 10
        env.native_trace = []
        env.observation = dict
        env.summary = lambda: dict(end=env.frame["time"])
        if not enabled:
            env._motion_recorder = None
        cmd = dict(move=[0, 0], brake=False, transform=True)

        def commands():
            cmd["move"][0] += 1
            return {"red": {"7": cmd}}

        env._commands = commands
        with patch.object(base, "reward", return_value={}), patch.object(base, "potential", return_value=0):
            row = env.step([0, 0], trace=trace)
        return row, env.match.moves, env.match.samples

    def test_equivalence_and_last_tick(self):
        for end in (1, 3, 4, 5):
            with self.subTest(end=end):
                row, moves, samples = self.run_case(end)
                groups = row["trace"].pop("motion_groups")
                self.assertEqual((row, moves, samples), self.run_case(end, enabled=False))
                row.pop("trace")
                self.assertEqual((row, moves, samples), self.run_case(end, trace=False))
                self.assertEqual(len(moves), min(end, 4))
                self.assertEqual(len(groups), (len(moves)+1)//2)
                for i, group in enumerate(groups):
                    self.assertAlmostEqual(group["dt"], (samples[i+1][0]-samples[i][0])/20)
                    self.assertEqual(group["after"]["time"], samples[i+1][0]/20)
                    self.assertEqual(group["before"]["xy"], [samples[i][1], 1])
                    self.assertEqual(group["displacement_m"], samples[i+1][1]-samples[i][1])

    def test_command_copy_and_missing_contact(self):
        row, _, _ = self.run_case(4)
        a, b = json.loads(json.dumps(row["trace"]["motion_groups"]))
        self.assertEqual(a["command"], dict(move=[1, 0], brake=False, transform=True))
        self.assertEqual(b["command"]["move"], [2, 0])
        self.assertEqual(a["before"]["contact"], "unknown")
        self.assertIs(a["after"]["contact"], False)
        self.assertEqual(a["after"], b["before"])
