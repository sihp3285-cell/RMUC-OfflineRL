import tempfile
import unittest
from pathlib import Path

import torch

from rm_rl.ally_coord7.model import AllyAwareMDNPolicy, save_ally_mdn_ckpt
from rm_rl.ally_coord7.offline_p3 import TwoHotValue
from rm_rl.ally_coord7.p3_probe import ProbePolicy
from rm_rl.ally_coord7.ppo_core import PPOConfig, RunningReturnNormalizer, clipped_value_loss
from rm_rl.ally_coord7.twohot_offline import value_batch, warmup


class OfflineValueTest(unittest.TestCase):
    def setUp(self):
        self.head = TwoHotValue(4, bins=11, limit=2.)
        self.x = torch.zeros(3, 11, requires_grad=True)
        self.y = torch.tensor([-100., 1., float("nan")])
        self.mask = torch.tensor([True, True, False])

    def test_raw_units_and_mask(self):
        b = value_batch(self.head, self.x, self.y, self.mask, scale=10.)
        self.assertEqual((b.count, b.saturated), (2, 1))
        self.assertAlmostEqual(float(b.raw_mse), 5000.5, places=4)
        torch.testing.assert_close(b.loss, self.head.loss(self.x, self.y, self.mask))
        b.loss.backward()
        self.assertTrue(self.x.grad.isfinite().all())
        self.assertEqual(self.x.grad[2].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            value_batch(self.head, self.x, self.y, ~self.mask)

    def test_clip_contract(self):
        cfg = PPOConfig()
        with self.assertRaises(ValueError):
            value_batch(self.head, self.x, self.y, self.mask, cfg=cfg)
        old = torch.tensor([5., -4., float("nan")], requires_grad=True)
        b = value_batch(self.head, self.x, self.y, self.mask, cfg=cfg, old_values=old,
                        scale=2., auxiliary_weight=.25)
        scalar = clipped_value_loss(self.head.decode(self.x[:2]), old[:2], self.y[:2], cfg, 2.)
        torch.testing.assert_close(b.loss, self.head.loss(self.x, self.y, self.mask) + .25*scalar)
        b.loss.backward()
        self.assertIsNone(old.grad)

    def test_warmup(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            path = Path(tmp) / "base.pt"
            save_ally_mdn_ckpt(path, AllyAwareMDNPolicy(torch.zeros(3,30,56), [], hidden=16, dense=True))
            m = ProbePolicy.from_base(path, "twohot").train()
            m.critic.requires_grad_(True)
            opt = torch.optim.Adam(m.critic.parameters(), lr=.001)
            norm = RunningReturnNormalizer()
            priv = torch.rand(3,1,m.privileged_dim, requires_grad=True)
            inputs = (torch.rand(3,1,374), torch.zeros(1,16), priv)
            actor = m.with_logits(*inputs)[0][:3]
            hist = warmup(m, opt, norm, inputs, self.y[:,None], self.mask[:,None])
            self.assertEqual(len(hist), 10)
            self.assertLess(hist[-1][0], hist[0][0])
            self.assertIsNone(priv.grad)
            before = [p.clone() for p in m.parameters()]
            self.assertEqual(warmup(m,opt,norm,inputs,self.y[:,None],torch.zeros(3,1,dtype=torch.bool)), [])
            self.assertEqual(norm.count.item(), 2)
            self.assertTrue(all(torch.equal(a,b) for a,b in zip(before,m.parameters())))
            for a,b in zip(actor, m.with_logits(*inputs)[0][:3]):
                self.assertTrue(torch.equal(a,b))
