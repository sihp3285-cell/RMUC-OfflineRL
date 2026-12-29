"""Synthetic protocol frames and stateful controller doubles only."""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from rm_rl.tunnel_sentry7.native_router import NativeDualRouter
from rm_rl.waypoint.protocol27 import FIELD_INDEX, FIELDS


def frame(x=4., hp=400., close=False):
    obs = np.zeros(334, np.float64)
    fields = {"ally.7.x": x, "ally.7.y": 5., "ally.7.hp": hp, "ally.7.max_hp": 400.}
    if close:
        fields.update({"enemy.1.x": x + 3., "enemy.1.y": 5.,
                       "enemy.1.alive": 1., "enemy.1.hp": 400.})
    for name, v in fields.items():
        i = FIELD_INDEX[name]
        obs[3*i:3*i+2] = v / FIELDS[i].scale, 1.
    return dict(obs=obs, decision_active=True, rnn_reset=False)


class Expert:
    def __init__(self, x):
        self.goal = np.array([x, 5.], np.float32)
        self.calls = self.resets = self.hidden = 0
        self.mode = "chase"
        self.task = object()
        self.events = []
        self.switches = 0

    def reset_temporal_state(self):
        self.resets += 1
        self.hidden = 0

    def predict(self, env, row, defense_goal=None):
        self.calls += 1
        self.hidden = self.hidden * 3 + 1
        env.command.task = self.task
        self.mode = row.get("mode", "chase")
        return self.goal if defense_goal is None else defense_goal

    def audit(self):
        return {"calls": self.calls}


class RouterTest(unittest.TestCase):
    def setUp(self):
        self.p, self.f = Expert(22), Expert(14)
        self.router = NativeDualRouter(self.p, self.f)
        self.env = SimpleNamespace(frame={}, command=SimpleNamespace())

    def step(self, t, row=None, goal=None):
        self.env.frame["time"] = t
        return self.router.predict(self.env, frame() if row is None else row, goal)

    def test_passthrough(self):
        ref = Expert(22)
        separate = SimpleNamespace(command=SimpleNamespace())
        for t in range(80):
            row = frame(x=4 + t % 10)
            goal = np.array([19., 6.]) if t % 3 else None
            got = self.step(t, row, goal)
            expected = ref.predict(separate, row, goal)
            self.assertEqual(got.tobytes(), expected.tobytes())
            self.assertIs(got, self.p.goal if goal is None else goal)
            self.assertEqual((self.p.hidden, self.p.calls), (ref.hidden, ref.calls))
        self.assertEqual((self.p.resets, self.f.calls), (0, 0))
        json.dumps(self.router.audit())

    def test_opening_and_drop(self):
        for t in range(25):
            self.assertIs(self.step(t, frame(hp=400 if t % 2 else 275)), self.p.goal)
        self.assertEqual(self.f.calls, 0)
        self.assertIs(self.step(25, frame(hp=275)), self.f.goal)
        self.assertEqual(self.router.audit()["native_router"]["triggers"], {"hp_drop": 1})

    def test_hold_release_cooldown(self):
        for t in (25, 34.99):
            self.assertIs(self.step(t), self.p.goal)
        for t in (35, 39, 46.99):
            self.assertIs(self.step(t), self.f.goal)
            self.assertIs(self.env.command.task, self.p.task)
        self.assertIs(self.step(47), self.p.goal)
        self.assertEqual((self.p.hidden, self.p.resets, self.f.resets), (1, 1, 1))
        self.assertIs(self.step(64.99, frame(hp=250)), self.p.goal)
        self.assertIs(self.step(65), self.p.goal)
        self.assertIs(self.step(75), self.f.goal)
        self.assertEqual((self.p.resets, self.f.resets), (1, 2))

    def test_recovery_interrupts_same_frame(self):
        self.step(25)
        self.step(35)
        self.assertIs(self.step(36, dict(frame(), mode="recovery")), self.p.goal)
        self.assertEqual(self.router.mode, "recovery")
        self.assertEqual((self.p.calls, self.f.calls, self.p.resets), (3, 1, 1))
        self.assertIs(self.router.events, self.p.events)
        self.router.reset()
        self.assertIs(self.step(0), self.p.goal)
        self.assertEqual(self.router.audit()["native_router"]["triggers"], {})

    def test_close_and_near_goal_break_stall(self):
        for t in (25, 35, 45):
            self.assertIs(self.step(t, frame(close=True)), self.p.goal)
        for t in (46, 56):
            self.assertIs(self.step(t, frame(x=21)), self.p.goal)
        self.assertEqual(self.f.calls, 0)

    def test_shadow(self):
        self.router = NativeDualRouter(self.p, self.f, shadow=True)
        for t in (25, 35, 40, 47):
            self.assertIs(self.step(t), self.p.goal)
        self.assertEqual((self.p.resets, self.f.calls, self.f.resets), (0, 0, 0))
        self.assertEqual(self.router.audit()["native_router"]["triggers"], {"stall": 1})

    def test_fallback_cannot_clear_primary_filter(self):
        self.env.command.filter = SimpleNamespace(current="original")
        def predict(view, row, defense_goal):
            view.command.filter.current = None
            return None
        self.f.predict = predict
        self.step(25)
        self.assertIs(self.step(35), self.p.goal)
        self.assertEqual(self.env.command.filter.current, "original")
        self.assertEqual(self.router.audit()["native_router"]["reason"], "fallback_unavailable")

    def test_inactive_and_reset_do_not_carry_stall_time(self):
        self.step(25)
        self.step(34, dict(frame(), decision_active=False))
        self.step(35)
        self.step(44, dict(frame(), rnn_reset=True))
        self.step(45)
        self.assertEqual(self.f.calls, 0)
        self.assertIs(self.step(55), self.f.goal)
