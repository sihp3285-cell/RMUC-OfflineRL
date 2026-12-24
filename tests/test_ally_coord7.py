"""Protocol fixtures and randomly initialized source networks only."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from rm_rl.ally_coord7.features import (
    COORD_FIELDS, SpatialTelemetryTracker, build_obs374, extract_coord_context,
)
from rm_rl.ally_coord7.model import (
    load_ally_mdn_ckpt, migrate_from_chase_or_mdn, save_ally_mdn_ckpt,
)
from rm_rl.ally_coord7.shaping import (
    CoordShapingConfig, compute_coordination_shaping, compute_spatial_diversity_metrics,
)
from rm_rl.continuous_recovery.model import Policy
from rm_rl.tactical_diversity7.model import TacticalChasePolicy
from rm_rl.tactical_diversity7.mdn_head import MDN2DHead
from rm_rl.tactical_mdn7.model import TacticalMDNPolicy
from rm_rl.waypoint.protocol27 import FIELD_INDEX, FIELDS


def put(obs, name, v, age=0):
    i = FIELD_INDEX[name]
    obs[3*i:3*i+3] = v / FIELDS[i].scale, 1, age / 5


def frame():
    obs = np.zeros(334, np.float32)
    for slot, x, y, age in (("ally.7", 10, 3, 0), ("ally.1", 13, 6, 0),
                            ("ally.3", 19, 5, 5), ("enemy.1", 13, 3, 0)):
        for k, v in zip(("x", "y", "hp"), (x, y, 350)):
            put(obs, f"{slot}.{k}", v, age)
    return obs


class FeaturesTest(unittest.TestCase):
    def test_received_only(self):
        obs = frame()
        ctx = extract_coord_context(obs)
        self.assertAlmostEqual(ctx["peer_front_x"], 13, places=5)
        self.assertAlmostEqual(ctx["peer_alive_frac"], 1/3)
        self.assertAlmostEqual(ctx["cross_angle_sin"], 1.)
        self.assertAlmostEqual(ctx["local_force_balance"], .25)
        v = build_obs374(obs)
        self.assertEqual(v.shape, (374,))
        self.assertEqual(v.dtype, np.float32)
        np.testing.assert_array_equal(v[358:], np.array([ctx[k] for k in COORD_FIELDS], np.float32))
        obs[3 * FIELD_INDEX["ally.1.x"]] = np.inf
        obs[-1] = np.nan
        self.assertTrue(np.isfinite(build_obs374(obs)).all())
        self.assertEqual(extract_coord_context(obs)["local_peer_count_8m"], 0)

    def test_tracker(self):
        obs = frame()
        tracker = SpatialTelemetryTracker()
        samples = []
        for i in range(6):
            put(obs, "ally.7.hp", 350 - 20*i)
            c = extract_coord_context(obs, tracker, i)
            samples.append([c["local_dwell_s_norm"], c["hp_drop_rate_ema"]])
        self.assertTrue((np.diff(samples, axis=0) > 0).all())
        self.assertAlmostEqual(c["pocket_dwell_pressure"], .25 * (.5 + samples[-1][1]))
        put(obs, "ally.7.x", 14)
        self.assertEqual(extract_coord_context(obs, tracker, 6)["local_dwell_s"], 0)
        with self.assertRaises(ValueError):
            tracker.update(obs, 2)
        tracker.reset()
        self.assertEqual(tracker.update(obs, 0), (0., 0.))

    def test_shaping(self):
        c = extract_coord_context(frame())
        cfg = CoordShapingConfig()
        sync, parts = compute_coordination_shaping(c, dict(c, x=14), 5, 0, cfg)
        self.assertGreater(parts["r_cross_angle"], 0.)
        self.assertGreater(parts["r_sync_advance"], 0.)
        alone = dict(c, local_force_balance=-.5, nearest_peer_dist=12,
                     local_dwell_s=20, peer_alive_frac=0.)
        bad, parts = compute_coordination_shaping(c, alone, 5, 2, cfg)
        self.assertLess(bad, sync)
        self.assertLess(parts["r_dwell_decay"], 0.)
        self.assertLess(parts["r_isolated_loss"], 0.)

    def test_metrics(self):
        single = compute_spatial_diversity_metrics([np.array([[10, 3]])])
        self.assertEqual(single["spatial_entropy_bits"], 0)
        self.assertEqual(single["pocket_pct"], 100)
        rows = compute_spatial_diversity_metrics([np.array([[9, 4], [14, 5]]),
                                                  np.array([[17, 8.5], [np.nan, 0]])])
        for metric in ("lane_lo_pct", "lane_mid_pct", "lane_up_pct", "enemy_half_pct",
                       "deep_enemy_pct", "pocket_pct"):
            self.assertAlmostEqual(rows[metric], 100/3)
        self.assertAlmostEqual(rows["own_half_pct"], 200/3)
        self.assertAlmostEqual(rows["p90_x"], 16.4)
        self.assertAlmostEqual(rows["spatial_entropy_bits"], np.log2(3))
        self.assertTrue(all(v == 0 for v in compute_spatial_diversity_metrics([]).values()))


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(73)
        self.grid = torch.randn(3, 30, 56)
        self.polygons = [[[1, 1], [2, 1], [2, 2], [1, 2]]] * 6
        self.x = torch.rand(5, 3, 374)
        self.x[0, 0] = torch.from_numpy(build_obs374(frame()))
        self.starts = torch.zeros(5, 3, dtype=torch.bool)
        self.starts[2, 0] = True
        self.priv = torch.randn(5, 3, 53)

    def test_migration(self):
        for source, width in [(Policy(self.grid, self.polygons), 334),
                              (TacticalChasePolicy(self.grid, self.polygons), 358),
                              (TacticalMDNPolicy(), 358)]:
            with self.subTest(source=type(source).__name__), torch.no_grad():
                h = torch.randn(3, source.hidden)
                result = source(self.x[..., :width], h, self.priv, self.starts)
                model, _ = migrate_from_chase_or_mdn(source.state_dict(), polygons=self.polygons)
                out = model.forward_mdn(self.x, h, self.priv, self.starts)
                self.assertEqual(out[1].shape, (5, 3, 4, 2))
                if len(result) == 3:
                    expected, actual = result[0].mean, out[1][..., 0, :]
                    self.assertTrue((out[0].argmax(-1) == 0).all())
                    torch.testing.assert_close(result[0].normal.scale, out[2][..., 0, :].exp(),
                                               atol=1e-5, rtol=0)
                else:
                    expected, actual = result[1], out[1][..., :3, :]
                for before, after in [(expected, actual), (result[-1], out[-1]),
                                      (result[-2], out[-2])]:
                    torch.testing.assert_close(before, after, atol=1e-5, rtol=0)
                fresh = model(self.x[2:, :1], torch.zeros(1, source.hidden))
                torch.testing.assert_close(fresh[1], out[1][2:, :1], atol=1e-5, rtol=0)

    def test_residual_mdn_import(self):
        old = TacticalChasePolicy(self.grid, self.polygons)
        old.mdn = MDN2DHead(128, 3, -3., -.4)
        h = torch.randn(3, 128)
        with torch.no_grad():
            dist, _, last = old(self.x[..., :358], h)
            ref = dist.mean[-1, :, None, :] + old.mdn(last)[1]
            model, _ = migrate_from_chase_or_mdn(dict(state_dict=old.state_dict(),
                                                      polygons=self.polygons))
            actual = model(self.x, h)[1][-1, :, :3]
            torch.testing.assert_close(actual, ref, atol=1e-5, rtol=0)

    def test_gradients_and_roundtrip(self):
        old = Policy(self.grid, self.polygons)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.pt"
            torch.save(dict(state_dict=old.state_dict(), polygons=self.polygons), path)
            model, _ = migrate_from_chase_or_mdn(path)
            h = torch.zeros(3, 128)
            opt = torch.optim.Adam(model.parameters(), lr=.001)
            for step in range(2):
                opt.zero_grad()
                result = model(self.x, h, self.priv, self.starts)
                loss = model.mdn.nll_loss(*result[:3], torch.randn(5, 3, 2))["loss"]
                loss.backward()
                for layer in [model.peer_entity[2], model.coord, model.mdn.projection]:
                    self.assertTrue(layer.weight.grad.isfinite().all())
                    self.assertGreater(layer.weight.grad.abs().sum(), 0)
                grad = model.mdn.projection.weight.grad.view(4, 5, -1)
                self.assertTrue((grad.abs().sum((1, 2)) > 0).all())
                if step:
                    self.assertGreater(model.peer_entity[0].weight.grad.abs().sum(), 0)
                opt.step()
            dest = Path(root) / "roundtrip.pt"
            save_ally_mdn_ckpt(dest, model, {}, "example")
            loaded, meta = load_ally_mdn_ckpt(dest)
            self.assertEqual(meta["signature"], "example")
            torch.testing.assert_close(loaded(self.x, h, self.priv), model(self.x, h, self.priv))

    def test_corridor_safe_goal_excludes_deadzone_and_central_kerb(self):
        from rm_rl.ally_coord7.controller import project_corridor_safe_goal

        # Top-left deadzone clamp
        g1 = project_corridor_safe_goal(np.array([6.0, 9.0]), np.array([5.5, 13.4]))
        self.assertLessEqual(float(g1[1]), 10.8)

        # Central highland kerb projection -> clean upper or lower open corridor
        g2 = project_corridor_safe_goal(np.array([10.0, 9.0]), np.array([15.2, 7.8]))
        self.assertGreaterEqual(float(g2[1]), 10.4)
        g3 = project_corridor_safe_goal(np.array([10.0, 4.0]), np.array([14.8, 6.2]))
        self.assertLessEqual(float(g3[1]), 3.8)

        # Cross-highland staged wing entry from own left side
        g4 = project_corridor_safe_goal(np.array([6.0, 8.0]), np.array([16.0, 7.8]))
        self.assertAlmostEqual(float(g4[0]), 10.2, places=2)
        self.assertGreaterEqual(float(g4[1]), 10.4)

    def test_absolute_bounds_and_relative_parity(self):
        from rm_rl.ally_coord7.model import decode_action
        from rm_rl.continuous_scratch.model import decode, decode_tensor
        latent = torch.tensor([[-100., 100.], [100., -100.], [0., 0.], [.5, -.3]])
        obs = self.x[:4, 0]
        result = decode_action(latent, obs, "absolute")
        self.assertTrue((result >= torch.tensor([1.2, .8])).all())
        self.assertTrue((result <= torch.tensor([26.8, 14.2])).all())
        torch.testing.assert_close(result[2], torch.tensor([14., 7.5]))
        np.testing.assert_allclose(decode_action(latent.numpy(), None, "absolute"),
                                   result.numpy(), atol=2e-6)
        torch.testing.assert_close(result, decode_action(latent, 1 - obs, "absolute"))
        np.testing.assert_array_equal(decode_action(latent.numpy(), obs.numpy()),
                                      decode(latent.numpy(), obs.numpy()))
        self.assertTrue(torch.equal(decode_action(latent, obs), decode_tensor(latent, obs)))
        with self.assertRaises(ValueError):
            decode_action(latent, obs, "unknown")

    def test_gate_norm_and_legacy_checkpoints(self):
        from rm_rl.ally_coord7.model import AllyAwareMDNPolicy
        h = torch.zeros(3, 128)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "model.pt"
            for enabled in (False, True):
                mode = "absolute" if enabled else "relative"
                model = AllyAwareMDNPolicy(self.grid, self.polygons, coord_mode=mode,
                                          gate_mlp=enabled, critic_norm=enabled)
                expected = model(self.x, h, self.priv, self.starts)
                if enabled:
                    expected[0].square().sum().backward()
                    self.assertIsNone(model.mdn.projection.weight.grad)
                    self.assertGreater(model.mode_gate[0].weight.grad.norm(), 0.)
                    self.assertIsInstance(model.critic[0], torch.nn.LayerNorm)
                save_ally_mdn_ckpt(path, model)
                payload = torch.load(path, weights_only=True)
                if not enabled:
                    for key in ("coord_mode", "gate_mlp", "critic_norm"):
                        payload.pop(key)
                    torch.save(payload, path)
                loaded, _ = load_ally_mdn_ckpt(path)
                self.assertEqual((loaded.coord_mode, loaded.gate_mlp, loaded.critic_norm),
                                 (mode, enabled, enabled))
                self.assertEqual(model.state_dict().keys(), loaded.state_dict().keys())
                for before, after in zip(expected, loaded(self.x, h, self.priv, self.starts)):
                    self.assertTrue(torch.equal(before, after))

    def test_controller_decodes_checkpoint_mode(self):
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from rm_rl.ally_coord7 import controller as c
        from rm_rl.ally_coord7.model import AllyAwareMDNPolicy, decode_action
        from rm_rl.recovery_supervisor7.resources import ResourceDemand
        obs = frame()
        env = SimpleNamespace(frame={"time": 0.}, command=Mock(spec=c.Boundary), planner=None)
        row = dict(obs=obs, decision_active=True, rnn_reset=False)
        with tempfile.TemporaryDirectory() as root, patch.object(c.StableController, "__init__", return_value=None):
            for mode in ("relative", "absolute"):
                model = AllyAwareMDNPolicy(self.grid, self.polygons, coord_mode=mode)
                path = Path(root) / "sample.pt"
                save_ally_mdn_ckpt(path, model)
                ctrl = c.AllyCoordMDNController({}, path)
                ctrl.demand = ResourceDemand()
                ctrl.bridge = None
                ctrl.mode = ctrl.previous_mode = "chase"
                ctrl.task = Mock()
                ctrl.mdn_model.forward_mdn = Mock(return_value=(
                    torch.zeros(1, 1, 4), torch.zeros(1, 1, 4, 2), None, None, ctrl.mdn_h))
                goal = ctrl._base_predict(env, row)
                np.testing.assert_array_equal(goal, decode_action(np.zeros(2), obs, mode))

    def test_temporal_reset_is_local(self):
        from rm_rl.ally_coord7.controller import AllyCoordMDNController
        ctrl = AllyCoordMDNController.__new__(AllyCoordMDNController)
        ctrl.mdn_h = hidden = torch.ones(1, 16)
        ctrl._mode_ticks_left = 7
        ctrl.demand = demand = object()
        ctrl.tracker = tracker = object()
        ctrl.events = ["prior"]
        ctrl.comp_tick_counts = {"mode_1": 23}
        ctrl.reset_temporal_state()
        self.assertIs(ctrl.mdn_h, hidden)
        self.assertEqual(hidden.count_nonzero(), 0)
        self.assertEqual(ctrl._mode_ticks_left, 0)
        self.assertIs(ctrl.demand, demand)
        self.assertIs(ctrl.tracker, tracker)
        self.assertEqual(ctrl.events, ["prior"])
        self.assertEqual(ctrl.comp_tick_counts, {"mode_1": 23})
