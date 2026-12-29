import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from scripts.arena import stock_cases211 as cases
from scripts.arena.combat_latency211 import measure


class Cases(unittest.TestCase):
    def test_schedule_and_isolation(self):
        m = cases.plan()
        self.assertEqual([s['seed'] for s in m['specs']], list(range(45071000,45071004)))
        for spec in m['specs']:
            path = m['config']['opponents'][spec['opponent']]
            def mock_game(args):
                self.assertEqual(cases.audit.profile(path), 'stock_case')
                self.assertEqual(args[-1], 'scoped')
                return {}
            with patch.object(cases.ev, '_run_tunnel_game', mock_game):
                cases.game((m['config'], 'r2_minibatch_final', spec, 'test'))
            with self.assertRaises(ValueError):
                cases.audit.profile(path)
            with tempfile.TemporaryDirectory() as tmp:
                copy = Path(tmp)/'other.py'
                copy.write_bytes(Path(path).read_bytes())
                with self.assertRaises(ValueError):
                    cases.audit.profile(copy)

    def test_once(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(cases,'OUT',Path(tmp)), \
                patch('sys.argv',['stock_cases211','--execute']):
            with self.assertRaises(FileExistsError):
                cases.main()

    def test_expiry(self):
        class Fake:
            hidden = 1
            def forward_mdn(self, x, h, starts):
                return torch.zeros(1,1,4), x, None, None, h
        data = dict(obs374=np.zeros((1,374)), chase_active=np.ones(1,bool),
                    mdn_reset=np.ones(1,bool), rnn_reset=np.ones(1,bool))
        for ttl, applied in [(6,1),(0,0)]:
            stats = measure(Fake(), data, 1, ttl=ttl, period=8)['stats']
            self.assertEqual((stats['applied'], stats['stale']), (applied,1-applied))
