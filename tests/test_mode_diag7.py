import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from rm_rl.ally_coord7.mode_diag import FLAGS, diagnose, load_sequence
from rm_rl.ally_coord7.model import decode_action


class MockPolicy(torch.nn.Module):
    hidden = 1

    def __init__(self):
        super().__init__()
        self.heads = torch.nn.Parameter(torch.tensor([[0., 0.], [1., 0.], [0., 1.], [-1., 0.]]))

    def forward_mdn(self, x, h, starts):
        logits = torch.tensor([2., 0., 0., 0.]).roll(int(h.item()) % 4)
        return logits[None, None], self.heads[None, None], None, None, h + 1


class Diagnostics(unittest.TestCase):
    def setUp(self):
        self.model = MockPolicy().eval()
        self.s = dict(time_s=np.arange(8, dtype='f'), obs374=np.zeros((8, 374), 'f'),
                      origin_xy=np.zeros((8, 2), 'f'))
        for flag in FLAGS:
            self.s[flag] = np.full(8, flag.endswith("active"))
        self.payload = dict(mode_hold_ticks=2)

    def test_reset_and_hold(self):
        self.s['mdn_reset'][[3, 6]] = True
        r = diagnose(self.model, self.payload, self.s)
        self.assertEqual(r['renewal_mode_counts'], [3, 0, 2, 0])
        self.assertEqual(list(r['comp_tick_counts'].values()), [6, 0, 2, 0])
        self.assertEqual(r['top12_logit_gap']['median'], 2)
        self.assertGreater(r['mode_mi'], 0)

    def test_boundaries(self):
        self.s['chase_active'][[1, 4]] = False
        self.s['decision_active'][1] = False
        self.s['rnn_reset'][6] = True
        self.assertEqual(diagnose(self.model, self.payload, self.s)['renewal_mode_counts'], [4, 0, 0, 0])

    def test_empty(self):
        self.s['chase_active'][:] = False
        r = diagnose(self.model, self.payload, self.s)
        self.assertEqual(sum(r['comp_tick_counts'].values()), 0)
        self.assertIsNone(r['mode_mi'])
        self.assertIsNone(r['tick_distances']['raw'])
        json.dumps(r, allow_nan=False)

    def test_decode_and_callback(self):
        original = self.model.heads.detach().clone()
        for coord in ('relative', 'absolute'):
            r = diagnose(self.model, dict(coord_mode=coord), self.s, lambda o, g: o)
            d = r['renewal_distances']
            self.assertEqual(d['planner_proj']['pooled_m']['mean'], 0)
            self.assertEqual(len(d['raw']['pairs_m']), 6)
            expected = decode_action(original.numpy(), self.s['obs374'][0, :334], coord)
            np.testing.assert_allclose(d['raw']['head_mean_xy'], expected)
            if coord == 'absolute':
                self.assertNotEqual(d['geom_wing'], d['geom_deck'])
            self.assertTrue(torch.equal(self.model.heads, original))
            json.dumps(r, allow_nan=False)

    def test_npz(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 's.npz'
            np.savez(p, **self.s)
            self.assertEqual(load_sequence(p)['obs374'].shape, (8, 374))
            self.s['time_s'][1] = np.nan
            np.savez(p, **self.s)
            with self.assertRaises(ValueError):
                load_sequence(p)
