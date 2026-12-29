import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import Future

from scripts.arena import eval_tunnel_sentry7 as ev


class CandidateTest(unittest.TestCase):
    def test_cumulative_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"trace.jsonl.gz"
            with gzip.open(path, "wt") as f:
                for n in (1,2,3):
                    print(json.dumps(dict(decision=dict(supervision=dict(comp_tick_counts={"mode_3":n})))), file=f)
            self.assertEqual(ev.trace_modes(path), {"mode_3":3})

    def test_labels(self):
        for label in ("../bad", "tunnel_forward_v1", "", "baseline_test"):
            with self.assertRaises(ValueError):
                ev.candidate_paths([f"{label}={__file__}"], [])
        with self.assertRaises(ValueError):
            ev.candidate_paths([f"a={__file__}"]*2, [])

    def test_shared_schedule_and_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = ["eval", "--out", str(root/"out"), "--mode", "full", "--seed-base", "29371000",
                    "--pool", str(ev.ROOT/"configs/league/pool_2773_v3.json"),
                    "--systems", "tunnel_forward_v1", "--ckpt", str(root/"base")]
            for name in ("base","a","b","c"):
                (root/name).write_text(name)
                if name != "base":
                    args.extend(["--candidate", f"{name}={root/name}"])
            def submit(fn, task):
                _, label, spec, *rest = task
                self.assertEqual(rest[-1], None if label=="tunnel_forward_v1" else str(root/label))
                future = Future()
                future.set_result(dict(**spec, system=label, comp_tick_counts={"mode_1":2},
                    metrics=dict(win=int(label=="a"),damage_dealt=0,deaths=0),
                    spatial=dict(enemy_half_pct=0,lane_mid_pct=0,pocket_pct=0),
                    diagnostics=dict(pos_x_max=0)))
                return future
            with patch("sys.argv", args), patch.object(ev,"ProcessPoolExecutor") as pool, \
                    patch.object(ev,"render_report",return_value=""), patch("builtins.print"):
                pool.return_value.__enter__.return_value.submit.side_effect = submit
                self.assertEqual(ev.main(), 0)
            report = json.loads((root/"out/development.json").read_text())
            self.assertEqual(len(json.loads((root/"out/episodes.json").read_text())),256)
            for group,n in (("all",64),("train_pool",52),("dev",12)):
                self.assertEqual(report[group]["a"]["paired"]["net_win_diff"], n)
                self.assertEqual(report[group]["b"]["comp_tick_counts"]["mode_1"], 2*n)
            manifest = json.loads((root/"out/manifest.json").read_text())
            for name in ("base","a","b","c"):
                self.assertEqual(manifest["hashes"][str(root/name)],ev.digest(root/name))

    def test_projection_switch(self):
        from types import SimpleNamespace
        with patch.object(ev.AllyCoordMDNController, "__init__", return_value=None), \
             patch.object(ev.AllyCoordMDNController, "_base_predict", return_value=(4, 5)), \
             patch.object(ev, "localization", return_value=(1, 2)), \
             patch.object(ev, "_project_deck_open") as waypoint, \
             patch.object(ev, "project_multi_route_goal") as direct:
            for kwargs in ({}, {"use_waypoint": False}):
                ctrl = ev.TunnelForwardController(keep_central_deck=True, **kwargs)
                ctrl.action_source = "chase_network"
                ctrl._base_predict(SimpleNamespace(planner="map"), {"obs": []})
            waypoint.assert_called_once_with((1, 2), (4, 5), "map")
            direct.assert_called_once_with((1, 2), (4, 5), "map", keep_central_deck=True)

    def test_projection_signature(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "base"
            ckpt.write_text("mock")
            def run(flag):
                out = root / flag
                args = ["eval", "--out", str(out), "--mode", "quick16", "--seed-base", "29471000",
                        "--pool", str(ev.ROOT/"configs/league/pool_2773_v3.json"),
                        "--systems", "tunnel_forward_v1", "--ckpt", str(ckpt),
                        "--candidate", f"wp={ckpt}", flag, f"other={ckpt}"]
                def submit(fn, task):
                    label, spec = task[1:3]
                    if flag != "--candidate":
                        self.assertEqual(task[-1], {"wp":"waypoint", "other":flag.split("-")[-1]}.get(label,"legacy"))
                    f = Future()
                    f.set_result(dict(**spec, system=label, comp_tick_counts={}, metrics=dict(win=0, damage_dealt=0, deaths=0),
                                      spatial=dict(enemy_half_pct=0, lane_mid_pct=0, pocket_pct=0),
                                      diagnostics=dict(pos_x_max=0)))
                    return f
                with patch("sys.argv", args), patch.object(ev, "ProcessPoolExecutor") as pool, \
                     patch.object(ev, "render_report", return_value=""), patch("builtins.print"):
                    pool.return_value.__enter__.return_value.submit.side_effect = submit
                    self.assertEqual(ev.main(), 0)
                return json.loads((out/"manifest.json").read_text())["signature"]
            self.assertNotEqual(run("--candidate"), run("--candidate-direct"))
            self.assertIn("other=direct", (root/"--candidate-direct/REPORT.md").read_text())
            self.assertNotEqual(run("--candidate-scoped"), run("--candidate-direct"))
            self.assertIn("other=scoped", (root/"--candidate-scoped/REPORT.md").read_text())

    def test_trace_height(self):
        arena = object.__new__(ev._TraceHeightArena)
        arena.frame, arena.side = {}, "red"
        with patch.object(ev.TunnelAsymmetricArena, "step", side_effect=[{}, {"trace": {}}]), \
             patch("rm_rl.continuous.env.sentry", return_value={"z": 0.36}) as get_robot:
            self.assertEqual(arena.step(None), {})
            get_robot.assert_not_called()
            self.assertEqual(arena.step(None, trace=True), {"trace": {"sentry_z_m": 0.36}})

    def test_scoped(self):
        from unittest.mock import Mock
        from rm_rl.tunnel_sentry7.corridor import project_deck_goal
        planner = Mock()
        planner.safe.valid.return_value = True
        planner.segment.return_value = False
        planner.waypoint.return_value = (6, 6)
        for a,b in [((2,2),(11.2,5.2)), ((16.8,9.8),(24,12))]:
            self.assertEqual(tuple(project_deck_goal(a,b,planner,scoped=True)), (6,6))
        self.assertEqual(tuple(project_deck_goal((2,2),(24,12),planner,scoped=True)), (24,12))
        planner.segment.return_value = True
        self.assertEqual(tuple(project_deck_goal((2,2),(12,7),planner,scoped=True)), (12,7))
        self.assertEqual(planner.waypoint.call_count, 2)
