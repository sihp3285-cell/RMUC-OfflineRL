"""Synthetic task sequences only. No Arena runtime."""
from dataclasses import replace
import unittest

from rm_rl.decision_arch7.arbitrator import TaskArbitrator
from rm_rl.decision_arch7.lifecycle import MissionTask
from rm_rl.decision_arch7.memory import DecisionMemory, OpponentMemory
from rm_rl.decision_arch7.types import Candidate, DecisionRecord, PreemptEvent, TaskState as S
from rm_rl.decision_arch7.utility import UtilityConfig, score_candidate, should_switch


def cand(kind, reward=65, **kwargs):
    return replace(Candidate(kind, kind, "zone", "north", 0., True, 1., reward, 0., 0.),
                   **kwargs)


class DecisionTest(unittest.TestCase):
    def setUp(self):
        self.mem = DecisionMemory()
        self.a, self.b = cand("A"), cand("B", 68)
        self.event = PreemptEvent("urgent", 1, 6, 15, {"candidate": cand("help", 1)})

    def test_threshold(self):
        task = MissionTask(self.a).start(0)
        for cost, result in [(4, (False, -3)), (1, (False, 0)), (0, (True, 1))]:
            self.assertEqual(should_switch(task, 65, self.b, 68, cost, 2), result)
        task.update_progress(1, goal_confirmed=True)
        self.assertTrue(should_switch(task, 65, self.b, 1, 4, 2)[0])

    def test_progress_and_clocks(self):
        task = MissionTask(replace(self.a, abs_deadline_s=50), no_progress_s=4).start(0)
        task.update_progress(0, 10)
        task.update_progress(3, 9.5)
        task.pause(4)
        task.update_progress(13, 9.5)
        self.assertEqual((task.state, task.exec_elapsed_s, task.abs_deadline_s), (S.PAUSED, 4, 50))
        task.resume(14)
        self.assertEqual(task.update_progress(16, 9.4), S.TRANSIT)
        self.assertEqual(task.update_progress(17, 9.3), S.FAILED)
        self.assertEqual(task.reason, "transit_no_progress")
        task = MissionTask(self.a, required_hold_s=10, no_progress_s=2).start(0)
        task.update_progress(1, 0, True)
        self.assertEqual(task.update_progress(10, 0, True), S.HOLD_ENGAGE)
        self.assertEqual(task.update_progress(11, 0, True), S.COMPLETE)

    def test_expired_takeover(self):
        b = replace(self.b, eta_s=7, abs_deadline_s=20)
        arb = TaskArbitrator({}, self.mem)
        task, _ = arb.step(0, [b])
        self.assertEqual(arb.step(6, [b], [self.event])[0].candidate.kind, "help")
        self.assertEqual(task.state, S.PAUSED)
        arb.step(10, [b], [self.event])
        for t in (15, 16):
            chosen, record = arb.step(t, [self.a, b])
            self.assertEqual(chosen.candidate, self.a)
            self.assertEqual(record.assessments[1].rejection, "window_expired_after_preempt")
        self.assertEqual(task.exec_elapsed_s, 6)
        self.assertEqual(task.state, S.CANCELLED)
        self.assertEqual(task.reason, "window_expired_after_preempt")
        self.assertFalse(self.mem.task.failures)

    def test_reconsider_and_deduplicate(self):
        arb = TaskArbitrator({}, self.mem)
        task, _ = arb.step(0, [self.a])
        arb.step(6, [self.a], [self.event])
        resumed, record = arb.step(8, [self.a], [self.event], {"goal_confirmed": True})
        self.assertIs(resumed, task)
        self.assertEqual(task.exec_elapsed_s, 6)
        self.assertIn("urgent:duplicate_or_inactive", record.notes)
        arb.step(9, [self.a], [replace(self.event, issued_at=9)])
        chosen, _ = arb.step(15, [self.a, self.b])
        self.assertEqual(chosen.candidate, self.b)
        self.assertEqual(task.reason, "superseded")

    def test_memory_scope_and_cost(self):
        a = replace(self.a, p_succ=.8, r_succ=100, time_cost=4, extra_loss=2)
        south = replace(a, route_bucket="south")
        key = (*a.scope, "route_invalid")
        self.mem.task.record_failure(key, 0)
        cfg = UtilityConfig()
        self.assertEqual(score_candidate(a, self.mem, 0, cfg), 34)
        self.assertGreater(score_candidate(a, self.mem, 20, cfg), 34)
        self.assertEqual(score_candidate(south, self.mem, 0, cfg), 74)
        self.mem.task.clear_evidence(*a.scope)
        self.assertEqual(score_candidate(a, self.mem, 0, cfg), 74)
        self.mem.switch.record("A", "B", 2)
        self.assertGreater(self.mem.switch.ping_pong_penalty("B", "A", 3), 0)
        self.assertEqual(self.mem.switch.ping_pong_penalty("B", "A", 18), 0)
        self.mem.env.observe(2, (1, 2), 1)
        self.assertEqual(self.mem.env.confidence(4.5)[2], .5)
        opponent = OpponentMemory(window=2)
        for sample in [(1, 0, 1), (0, 1, 0), (0, 0, 1)]:
            opponent.observe(*sample)
        self.assertEqual(list(opponent.summary().values()), [0, .5, .5])

    def test_ablations(self):
        counts = []
        for group in "ABCD":
            arb = TaskArbitrator(dict(base_tol=2, ping_pong_cost=4), DecisionMemory(),
                                 enable_hysteresis=group != "A", enable_memory=group in "CD",
                                 enable_preempt_recheck=group == "D")
            choices = []
            for t, delta in enumerate([-1, 1, -1, 4, -4, 4, -4, 4]):
                task, rec = arb.step(t, [self.a, cand("B", 65 + delta)])
                self.assertIsInstance(rec, DecisionRecord)
                self.assertEqual(len(rec.assessments), 2)
                self.assertEqual(sum(r.rejection is None for r in rec.assessments), 1)
                self.assertEqual(task.candidate.key, rec.selected)
                choices.append(rec.selected)
            counts.append(sum(a != b for a, b in zip(choices, choices[1:])))
            b = replace(self.b, eta_s=7, abs_deadline_s=20)
            arb.step(8, [b])
            arb.step(9, [b], [self.event])
            chosen, _ = arb.step(15, [self.a, b])
            self.assertEqual(chosen.candidate.kind, "A" if group == "D" else "B")
        self.assertEqual(counts, [7, 5, 1, 1])

    def test_no_valid_option_and_failure(self):
        arb = TaskArbitrator({}, self.mem)
        arb.step(0, [self.a])
        task, rec = arb.step(1, [self.a, replace(self.b, valid=False)],
                             active_progress={"route_ok": False})
        self.assertEqual(task.candidate.kind, "idle")
        self.assertEqual(rec.assessments[1].rejection, "invalid")
        self.assertEqual(list(self.mem.task.failures), [(*self.a.scope, "route_invalid")])

    def test_changed_window_or_eta_can_reenter(self):
        for change in (dict(abs_deadline_s=30), dict(eta_s=4)):
            arb = TaskArbitrator({}, DecisionMemory())
            b = replace(self.b, eta_s=7, abs_deadline_s=20)
            paused, _ = arb.step(0, [b])
            arb.step(6, [b], [self.event])
            arb.step(15, [self.a, b])
            fresh = replace(b, **change)
            new, _ = arb.step(16, [self.a, fresh])
            self.assertEqual(new.candidate, fresh)
            self.assertIsNot(new, paused)

    def test_event_priority_validity_and_invalidated_pause(self):
        arb = TaskArbitrator({}, self.mem)
        arb.step(0, [self.a], [self.event])
        urgent = replace(self.event, kind="critical", severity=3,
                         payload={"candidate": cand("other")})
        expired = replace(self.event, kind="stale", expires_at=6, severity=4)
        task, rec = arb.step(6, [self.a], [self.event, urgent, expired])
        self.assertEqual(task.candidate.kind, "other")
        self.assertIn("stale:duplicate_or_inactive", rec.notes)
        task, rec = arb.step(15, [replace(self.a, valid=False), self.b])
        self.assertEqual(task.candidate, self.b)
        self.assertIn("invalid_after_preempt", rec.notes)
        self.assertFalse(self.mem.task.failures)

    def test_hold_cost_and_audit(self):
        cfg = {"switch_costs": {"A->B": 1}, "engage_interrupt_cost": 3, "base_tol": 1}
        arb = TaskArbitrator(cfg, self.mem)
        arb.step(0, [self.a])
        task, rec = arb.step(1, [self.a, self.b], active_progress={"engaged_or_holding": True})
        self.assertEqual(task.state, S.HOLD_ENGAGE)
        self.assertEqual((rec.switch_cost, rec.tolerance, rec.margin), (4, 1, -2))
        self.assertEqual(rec.assessments[1].rejection, "below_threshold")
        self.assertEqual(rec.assessments[0].score, 65)

    def test_pause_does_not_count_as_hold(self):
        task = MissionTask(self.a, required_hold_s=5).start(0)
        task.update_progress(1, 0, True)
        task.pause(3)
        task.resume(30)
        self.assertEqual(task.update_progress(32, 0, True), S.HOLD_ENGAGE)
        self.assertEqual(task.update_progress(33, 0, True), S.COMPLETE)


class AdapterTest(unittest.TestCase):
    def setUp(self):
        from unittest.mock import patch
        from rm_rl.decision_arch7 import controller
        self.module = controller
        for name in ("StableController", "PretrainedMDNController", "AllyCoordMDNController"):
            ctx = patch.object(controller, name)
            ctx.start()
            self.addCleanup(ctx.stop)

    def fixture(self, x, **kwargs):
        from types import SimpleNamespace
        from unittest.mock import Mock
        import numpy as np
        from rm_rl.recovery_supervisor7.resources import ResourceDemand
        from rm_rl.waypoint.protocol27 import FIELD_INDEX, FIELDS
        obs = np.zeros(334, np.float32)
        for key, v in dict(x=x, y=4, hp=45, max_hp=100, alive=1, allowance=90).items():
            i = FIELD_INDEX["ally.7." + key]
            obs[3*i:3*i+2] = v / FIELDS[i].scale, 1
        demand = ResourceDemand()
        def predict(env, row, defense_goal):
            demand.update(row["obs"], env.frame["time"])
            return np.array([12., 7.])
        incumbent = SimpleNamespace(demand=demand, predict=Mock(side_effect=predict), mode="chase")
        ctrl = self.module.DecisionArchController({}, incumbent_ctrl=incumbent, **kwargs)
        return ctrl, SimpleNamespace(frame={"time": 1.}), dict(obs=obs, decision_active=True)

    def test_depth_and_projection(self):
        from unittest.mock import Mock
        projector = Mock(return_value=[11., 6.])
        ctrl, env, row = self.fixture(16, group="D_forward_core_7p",
                                      deep_hp_enter=.5, goal_projector=projector)
        self.module.StableController.assert_not_called()
        self.assertEqual(ctrl.predict(env, row), [11., 6.])
        ctrl.baseline.predict.assert_called_once()
        projector.assert_called_once()
        self.assertAlmostEqual(projector.call_args.args[0][0], 16., places=5)
        self.assertFalse(self.module.AllyCoordMDNController.call_args.kwargs["corridor_guard"])
        self.assertEqual(ctrl.arbitrator.active.candidate.kind, "emergency_supply")
        self.assertTrue(ctrl.baseline.demand.active)
        self.assertEqual(ctrl.baseline.demand.hp_enter, .4)
        self.assertEqual(ctrl.preempt_count, 1)

    def test_shallow_and_legacy_defaults(self):
        for group in self.module.ABLATION_GROUPS:
            with self.subTest(group=group):
                ctrl, env, row = self.fixture(18., group=group)
                ctrl.predict(env, row)
                self.assertEqual(ctrl.preempt_count, 0)
                self.assertFalse(ctrl.demand_monitor.active)
                self.assertIsNone(ctrl.goal_projector)
                if ctrl.enable_ally_coord:
                    self.assertEqual(self.module.AllyCoordMDNController.call_args.kwargs["corridor_guard"],
                                     ctrl.unified_guard)
        ctrl, env, row = self.fixture(15.99, deep_hp_enter=.5)
        ctrl.predict(env, row)
        self.assertEqual(ctrl.preempt_count, 0)

    def test_callback_restores_thresholds_on_executor_error(self):
        ctrl, env, row = self.fixture(12, hp_enter_fn=lambda origin, base: base + .1)
        ctrl.baseline.predict.side_effect = RuntimeError("mock failure")
        with self.assertRaisesRegex(RuntimeError, "mock failure"):
            ctrl.predict(env, row)
        self.assertEqual(ctrl.arbitrator.active.candidate.kind, "emergency_supply")
        self.assertEqual(ctrl.baseline.demand.hp_enter, .4)
        self.assertEqual(ctrl.demand_monitor.hp_enter, .4)

    def test_clean_candidates_under_pressure(self):
        from unittest.mock import patch
        from rm_rl.decision_arch7 import candidates
        ctrl, env, row = self.fixture(12., group="D_forward_core_7p", disable_legacy_mdn=True)
        self.module.PretrainedMDNController.assert_not_called()
        self.assertIsNone(ctrl.mdn_best)
        self.assertIsNone(ctrl.mdn_final)
        allowed = {"baseline_8192", "central_lock", "ally_press", "ally_evade"}
        pack = [(2., 11., 4., 1), (3., 12., 5., 3)]
        for now, link, enemies in [(10, .9, pack), (60, 0., []), (90, 0., []), (110, .1, pack)]:
            ctx = dict(enemies=enemies, trailing=True, hp_frac=.9, ally_covering=False,
                       enemy_ctrl=link > .5)
            with patch.object(candidates, "extract_tactical_context", return_value=ctx):
                args = dict(link_degraded_ema=link, idle_no_enemy_s=20., demand_active=False,
                            coord_ctx={}, forward_core_mode=True)
                def pool(**options):
                    return candidates.build_candidates_and_events(
                        row["obs"], now, None, None, DecisionMemory(), **args, **options)[1]
                self.assertEqual({c.executor_id for c in pool()}, allowed | {"mdn_v4_best", "mdn_v4_final"})
                self.assertEqual({c.executor_id for c in pool(include_legacy_mdn=False)}, allowed)
                env.frame["time"] = now
                ctrl.link_degraded_ema = link
                ctrl.predict(env, row)
                self.assertIn(ctrl.arbitrator.active.candidate.executor_id, allowed)

    def test_injected_identity_handoffs(self):
        from unittest.mock import Mock
        from types import SimpleNamespace
        shared = Mock(mode="chase")
        shared.predict.return_value = None
        ctrl, env, row = self.fixture(12., group="D_forward_core_7p", disable_legacy_mdn=True,
                                      ally_press_ctrl=shared, ally_evade_ctrl=shared)
        for factory in (self.module.StableController, self.module.AllyCoordMDNController,
                        self.module.PretrainedMDNController):
            factory.assert_not_called()
        ctrl.baseline.reset_temporal_state = Mock()
        def step(name):
            task = SimpleNamespace(candidate=cand(name, executor_id=name))
            record = SimpleNamespace(reason="mock", notes=[], selected=(name,), margin=None, state=S.TRANSIT)
            ctrl.arbitrator.step = Mock(return_value=(task, record))
            ctrl.predict(env, row)
        step("baseline_8192")
        step("recovery_supervisor")
        ctrl.baseline.reset_temporal_state.assert_not_called()
        ctrl._stall_anchor = ctrl._unstick_goal = object()
        ctrl._stall_since = 1.
        step("ally_press")
        self.assertIsNone(ctrl._stall_anchor)
        self.assertIsNone(ctrl._stall_since)
        self.assertIsNone(ctrl._unstick_goal)
        ctrl._stall_since = 2.
        step("ally_press")
        step("ally_evade")
        self.assertEqual(ctrl._stall_since, 2.)
        shared.reset_temporal_state.assert_called_once()
        step("baseline_8192")
        step("recovery_supervisor")
        ctrl.baseline.reset_temporal_state.assert_called_once()
        self.assertEqual(shared.predict.call_count, 3)

    @staticmethod
    def planner(valid):
        from types import SimpleNamespace
        return SimpleNamespace(safe=SimpleNamespace(valid=valid),
                               guard=SimpleNamespace(height=lambda p: 0.),
                               segment=lambda *args: True, route=lambda *args: [])

    def test_geometry_override(self):
        import numpy as np
        for xy in ((14., 7.5), (7., 13.)):
            origin = np.array(xy)
            goal = origin + [6., 0.]
            planner = self.planner(lambda p: np.allclose(p, origin + [1.5, 0.]))
            for fn, count in ((None, 0), (lambda p: True, 1), (lambda p: False, 0)):
                ctrl, _, _ = self.fixture(12., unstick_valid_fn=fn)
                for now in (0., 4.5):
                    out = ctrl._apply_stall_unstick(origin, goal, now, 0, planner)
                self.assertEqual(ctrl.unstick_triggers, count)
                np.testing.assert_allclose(out, origin + [1.5, 0.] if count else goal)

    def test_recovery_window(self):
        import numpy as np
        ctrl, env, row = self.fixture(16., group="D_forward_core_7p", deep_hp_enter=.5,
                                      unstick_in_recovery=True, disable_legacy_mdn=True)
        env.planner = self.planner(lambda p: True)
        for now in (0., .8, 5.99, 6.):
            env.frame["time"] = now
            ctrl.predict(env, row)
            self.assertEqual(ctrl.unstick_triggers, int(now >= 6.))
        origin = np.array([0., 3.])
        far = np.array([12., 7.])
        def run(t, goal=far):
            return ctrl._apply_stall_unstick(origin, goal, t, 0, env.planner, recovery=True)
        ctrl.resource.ready = True
        self.assertIs(run(6.1), far)
        self.assertIsNone(ctrl._unstick_goal)
        ctrl.resource.ready = False
        run(7.)
        near = np.array([1.8, 3.])
        self.assertIs(run(14., near), near)
        self.assertIs(run(15.), far)
        self.assertIs(run(20.99), far)
        self.assertIsNot(run(21.), far)
        self.assertEqual(ctrl.unstick_triggers, 2)
        ctrl, _, _ = self.fixture(12.)
        run(0.)
        self.assertIs(run(60.), far)
        self.assertEqual(ctrl.unstick_triggers, 0)

    def test_default_groups_keep_legacy_handoffs(self):
        for group in self.module.ABLATION_GROUPS:
            with self.subTest(group=group):
                factory = self.module.PretrainedMDNController
                factory.reset_mock()
                ctrl = self.module.DecisionArchController({}, group=group)
                self.assertEqual(factory.call_count, 2)
                self.assertFalse(ctrl.unstick_in_recovery)
                self.assertIsNone(ctrl.unstick_valid_fn)
                ctrl._stall_since = 3.
                ctrl._activate(ctrl.mdn_final)
                ctrl.mdn_final.reset_temporal_state.assert_not_called()
                self.assertEqual(ctrl._stall_since, 3.)

    def test_held_point_must_remain_valid(self):
        import numpy as np
        allowed = True
        ctrl, _, _ = self.fixture(12., unstick_valid_fn=lambda p: allowed)
        planner = self.planner(lambda p: True)
        origin, goal = np.array([14., 7.]), np.array([20., 7.])
        def run(t):
            return ctrl._apply_stall_unstick(origin, goal, t, 0, planner)
        run(0.)
        self.assertIsNot(run(5.), goal)
        allowed = False
        self.assertIs(run(5.1), goal)
        self.assertIsNone(ctrl._unstick_goal)
