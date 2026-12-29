import tempfile
import unittest
from pathlib import Path

import torch

from rm_rl.ally_coord7.model import AllyAwareMDNPolicy, save_ally_mdn_ckpt
from rm_rl.ally_coord7.p3_probe import ProbePolicy


class ProbeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(10)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "base.pt"
        base = AllyAwareMDNPolicy(torch.zeros(3,30,56), [], dense=True, hidden=16,
                                  coord_mode="absolute", gate_mlp=True, critic_norm=True)
        save_ally_mdn_ckpt(self.path, base)
        self.obs = torch.rand(7,2,374)
        self.obs[...,1:334:3] = 1
        self.obs[...,2:334:3] = 0
        self.h = torch.zeros(2,16)
        self.priv = torch.randn(7,2,base.privileged_dim,requires_grad=True)
        self.starts = torch.zeros(7,2)
        self.starts[3,0] = 1

    def step(self, model, opt):
        opt.zero_grad(set_to_none=True)
        out, logits = model.with_logits(self.obs,self.h,self.priv,self.starts)
        if logits is None:
            loss = out[0].square().mean() + out[1].square().mean()
        else:
            self.assertEqual(logits.shape,(7,2,101))
            self.assertEqual(out[3].shape,(7,2))
            loss = model.adapter.loss(logits, torch.ones(7,2), torch.ones(7,2,dtype=torch.bool))
        loss.backward()
        self.assertIsNone(self.priv.grad)
        self.assertTrue(all(p.grad is None for p in model.parameters() if not p.requires_grad))
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in model.adapter.parameters()))
        opt.step()
        return loss.item()

    def roundtrip(self, variant):
        rng = torch.get_rng_state()
        model = ProbePolicy.from_base(self.path, variant).train()
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        opt = torch.optim.Adam(model.adapter.parameters(), lr=.001)
        before = [p.detach().clone() for p in model.adapter.parameters()]
        self.step(model,opt)
        self.assertTrue(any(not torch.equal(a,b) for a,b in zip(before,model.adapter.parameters())))
        snap = model.snapshot(opt)
        clone = ProbePolicy.from_base(self.path,variant,seed=7).train()
        opt2 = torch.optim.Adam(clone.adapter.parameters(), lr=.2)
        clone.restore(snap,opt2)
        self.assertEqual(self.step(model,opt),self.step(clone,opt2))
        torch.testing.assert_close(model.state_dict(),clone.state_dict(),atol=0,rtol=0)

    def test_attention_resume(self):
        self.roundtrip("attention")

    def test_twohot_resume(self):
        self.roundtrip("twohot")

    def test_no_cross_load(self):
        a = ProbePolicy.from_base(self.path,"attention")
        b = ProbePolicy.from_base(self.path,"twohot")
        opt = torch.optim.Adam(a.adapter.parameters())
        with self.assertRaises(ValueError):
            b.restore(a.snapshot(opt),torch.optim.Adam(b.adapter.parameters()))
        with self.assertRaises(RuntimeError):
            b.train()(self.obs,self.h,self.priv,self.starts)

    def test_reset_and_privilege(self):
        for variant in ("attention","twohot"):
            m = ProbePolicy.from_base(self.path,variant)
            out = m(self.obs,self.h,self.priv,self.starts)
            alt = m(self.obs,self.h,self.priv+5,self.starts)
            for i in (0,1,2,4):
                torch.testing.assert_close(out[i],alt[i],rtol=0,atol=0)
            suffix = m(self.obs[3:],self.h,self.priv[3:],self.starts[3:])
            for i in (0,1,2,3):
                torch.testing.assert_close(out[i][3:,0],suffix[i][:,0])
