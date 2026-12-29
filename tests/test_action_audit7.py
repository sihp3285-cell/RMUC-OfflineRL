import unittest
from collections import Counter
from rm_rl.tunnel_sentry7.action_audit import EXAMPLES, HOLDOUT, audit_frame, profile
from rm_rl.tunnel_sentry7.eval_cache import index_rows


class Audit(unittest.TestCase):
    def test_ranges(self):
        for slot, limit in {1:14, 3:10, 4:10, 7:7}.items():
            for d, reason in [(limit, 'allowed'), (limit+.01, 'outside'), (None, 'unknown')]:
                obs = dict(team='red', robots=[dict(team='red', slot=slot, x=0, y=0)],
                           enemies=[dict(id='blue-3', x=d or 1, y=0)])
                raw = dict(move=[1, 0], fire=True, _audit_target_id='blue-3' if d else None)
                counts = Counter()
                cmd = audit_frame(obs, {str(slot): raw}, {slot:limit}, counts)[str(slot)]
                self.assertEqual(cmd, dict(move=[1, 0], fire=reason=='allowed'))
                self.assertTrue(raw['fire'])
                self.assertEqual(counts[reason], 1)

    def test_astra_same_frame(self):
        from types import SimpleNamespace
        from rm_rl.tunnel_sentry7.action_audit import install
        obs = dict(team="red", time=1, robots=[dict(team="red", slot=7, x=0, y=0)],
                   enemies=[dict(id="blue-3", x=5, y=0)])
        cmd = {"7": dict(fire=True, aim=.3, pitch=.2)}
        runner = SimpleNamespace(act=lambda obs, state: (cmd, state))
        install(runner, {7:7})
        for t, aim, expected in [(1,.3,True), (0,.3,False), (1,.4,False)]:
            lock = dict(since=t, aim=aim, pitch=.2, id="blue-3")
            self.assertEqual(runner.act(obs, {"locks":{"red-7":lock}})[0]["7"]["fire"], expected)

    def test_source(self):
        from types import SimpleNamespace
        from rm_rl.tunnel_sentry7.action_audit import install
        robot = dict(team="red", slot=1, x=0, y=0)
        obs = dict(team="red", robots=[robot], time=1, bases={"blue":dict(x=12,y=0)})
        cmd = dict(aim=.1, pitch=.2, fire=True)
        module = SimpleNamespace(base_fire=lambda r,c:cmd, weapon=None, artillery=None, breach_shot=None)
        def act(obs, state):
            if state:
                module.base_fire(robot, SimpleNamespace(enemy="blue"))
            return {"1":cmd}, {}
        runner = SimpleNamespace(module=module, act=act)
        install(runner, {1:14})
        self.assertTrue(runner.act(obs, True)[0]["1"]["fire"])
        self.assertFalse(runner.act(obs, False)[0]["1"]["fire"])

    def test_rune_is_separate_and_still_blocked(self):
        from types import SimpleNamespace
        from rm_rl.tunnel_sentry7.action_audit import install
        mod = SimpleNamespace(opening_rune=lambda r,c: dict(aim=.2, pitch=.1, fire=True))
        def act(obs, state):
            return {"7":mod.opening_rune({"slot":7}, SimpleNamespace(team="blue"))}, {}
        runner = SimpleNamespace(module=mod, act=act)
        install(runner, {7:7})
        cmd, _ = runner.act(dict(team="blue", robots=[], time=.3), {})
        self.assertFalse(cmd["7"]["fire"])
        self.assertEqual(runner.action_counts, {"rune_blocked":1, "changed":1})

    def test_split(self):
        self.assertEqual(profile('legacy.py'), 'legacy')
        self.assertEqual(profile(EXAMPLES/'gpt63_astra_persistent/strategy.py'), 'action')
        for name in HOLDOUT:
            with self.assertRaises(ValueError):
                profile(EXAMPLES/name/'strategy.py')

    def test_duplicate(self):
        spec = dict(seed=1, side='red', suite='a', opponent='b', teammate='c', link='d')
        row = dict(spec, system='v1')
        with self.assertRaises(ValueError):
            index_rows([spec], ['v1'], [row, row])
