import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from scripts.station_experiment import collect, selector
from scripts.station_experiment.cases import band, motion


class BranchTests(unittest.TestCase):
    def test_range_boundaries(self):
        self.assertEqual([band(v) for v in (0, 3.99, 4., 8.99, 9., 15.)],
                         ["near", "near", "mid", "mid", "far", "far"])

    def test_rejected_route_is_not_a_current_command(self):
        class Map:
            margin = .4
            boxes = []

            def valid(self, p):
                return True

        guard = Map()
        planner = SimpleNamespace(safe=guard, route=lambda a, b: [a, b])
        task = SimpleNamespace(kind="recovery", phase="transit", inside=False, last_progress=0., planner=planner)
        boundary = collect.PublishedBoundary({"hysteresis": {}, "boundary": {}}, task)
        fields = motion.features("red", (6., 7.))
        self.assertIsNotNone(boundary.apply(fields, [1., 1.], 1., guard))
        planner.route = lambda a, b: None
        self.assertIsNone(boundary.apply(fields, [4., 4.], 2., guard))
        self.assertTrue(boundary.last["route_unavailable"])
        obs = boundary.vector(fields, 3.)
        self.assertEqual((obs[320], obs[324]), (0., 0.))
        planner.route = lambda a, b: [a, b]
        self.assertIsNotNone(boundary.apply(fields, [4., 4.], 3., guard))

    def test_hybrid_keeps_expert_after_transition_and_allocates_correct_memory(self):
        ctrl = collect.Proposal("hybrid")
        task = SimpleNamespace(phase="transit", planner=SimpleNamespace(waypoint=lambda a, b: np.asarray([2., 3.])),
                               goal=np.asarray([1., 1.]))
        obs = np.zeros(366, np.float32)
        obs[:318] = motion.features("red", (6., 7.))

        class Dummy:
            hidden = 256

            def __call__(self, x, h):
                return SimpleNamespace(mean=torch.zeros(1, 1, 2)), None, h + 1

        with patch.object(collect, "network", return_value=Dummy()), \
                patch.object(collect, "distance", side_effect=[6., 3., 5.]):
            ctrl.predict(obs, task, None)
            self.assertIsNone(ctrl.hidden)
            ctrl.predict(obs, task, None)
            ctrl.predict(obs, task, None)
            self.assertEqual(ctrl.hidden.shape, (1, 256))
            self.assertEqual(ctrl.hidden.min().item(), 2.)

    def test_gate_requires_genuine_complementarity(self):
        data = np.zeros((48, 5))
        data[:8, 0] = 1
        self.assertFalse(selector.gate(data)["passed"])
        data[8:10, 1] = 1
        self.assertFalse(selector.gate(data)["passed"])
        data[10, 1] = 1
        self.assertTrue(selector.gate(data)["passed"])

    def test_selection_uses_predictions_and_time_only_for_ties(self):
        scores = np.asarray([[[.6, .1, .9], [.7, .8, .9]], [[.5, .4, .9], [.5, .5, 0.]]])
        self.assertEqual(selector.choices(scores).tolist(), [1, 0])
        self.assertEqual(selector.best_fixed(scores), 1)

    def test_unseen_change_of_constant_input_is_ignored(self):
        out = selector.normalize(torch.tensor([[4., 1.]]), torch.tensor([2., 0.]), torch.tensor([1., 0.]))
        torch.testing.assert_close(out, torch.tensor([[2., 0.]]))

    def test_duplicate_rows_fail_before_fitting(self):
        plan = dict(smoke=False, cases=[dict(key="a", split="dev")], arms=["direct", "route"])
        with patch.object(selector, "read", return_value=[dict(key="a", arm="direct")]*2):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                selector.check_pairs(collect.Path("."), plan, "development")


if __name__ == "__main__":
    unittest.main()
