"""Isolated runtime smoke tests with temporary synthetic checkpoints."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import torch

from rm_rl.continuous.control import MapGuard
from rm_rl.continuous_recovery.model import Policy as Chase, save as save_chase
from rm_rl.goal_contract7.model import Policy as Recovery, save as save_recovery
from rm_rl.radar_resilience.handoff import ReceivedFrame
from rm_rl.radar_stability.runtime import BaselineRadarRuntime, StableRadarRuntime


class FlatFixture(MapGuard):
    def height(self, point):
        return 0.


def identity(x, y):
    return x, y


def frame(command, payload, route, stamp=0.):
    return ReceivedFrame(command, payload, stamp, stamp, route)


class RadarCoreTests(unittest.TestCase):
    def test_two_real_model_loaders_and_both_runtime_entries(self):
        torch.set_num_threads(1)
        config = json.loads((Path(__file__).resolve().parents[1] / 'configs/radar/core_example.json').read_text())
        supply = {'id': 'red_supply', 'x': 3., 'y': 4., 'polygon': [[2., 3.], [4., 3.], [4., 5.], [2., 5.]]}
        outpost = {'id': 'red_outpost', 'x': 9., 'y': 8., 'polygon': [[8., 7.], [10., 7.], [10., 9.], [8., 9.]]}
        geometry = FlatFixture(dict(obstacles=[], forbidden=[], outposts={'red':[9., 8.]}, zones=[supply, outpost]))
        polygons = [supply['polygon']] * 6
        grid = np.zeros((3, 30, 56), np.float32)
        with tempfile.TemporaryDirectory() as root:
            config.update(chase=str(Path(root)/'chase.pt'), candidate_recovery=str(Path(root)/'recovery.pt'))
            save_chase(config['chase'], Chase(grid, polygons, 8), {'hidden': 8}, 'synthetic')
            save_recovery(config['candidate_recovery'], Recovery(grid, polygons, 8), {'hidden': 8}, 'synthetic')
            baseline = BaselineRadarRuntime(config, 'red', geometry, identity, identity)
            stable = StableRadarRuntime(config, 'red', geometry, identity, identity)
            point = frame(0x0203, struct.pack('<fff', 3., 4., 0.), 'relay')
            for runtime in (baseline, stable):
                self.assertTrue(runtime.offer(point))
            self.assertIsNotNone(baseline.poll(.25))
            self.assertIsNone(stable.poll(.25))

            clock = frame(0x0001, struct.pack('<BHQ', 0x41, 420, 0), 'direct', .4)
            field = frame(0x0101, bytes(8), 'direct', .5)
            self.assertTrue(stable.offer(clock))
            self.assertTrue(stable.offer(field))
            target = stable.poll(.55)
            self.assertIsNotNone(target)
            self.assertTrue(geometry.valid(target))
            self.assertAlmostEqual(stable.issued_s, .55)
            self.assertIsNone(stable.poll(1.))
            self.assertIsNone(stable.poll(3.5))


if __name__ == '__main__':
    unittest.main()
