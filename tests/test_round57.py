import json
from pathlib import Path
import tempfile
import unittest

import torch
from rm_rl.ally_coord7.model import load_ally_mdn_ckpt, save_ally_mdn_ckpt
from rm_rl.ally_coord7.ppo_core import PPOConfig, ppo_update_step, RunningReturnNormalizer
from rm_rl.ally_coord7.transfer import TransferSpec, build_transferred_policy
from rm_rl.tunnel_sentry7.eval_cache import digest, reuse, seal
import test_ppo_core7 as core


class Round5Test(unittest.TestCase):
    def test_twohot(self):
        base, data = core.CoreTest().rollout()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.pt"
            save_ally_mdn_ckpt(path, base)
            # Dense policies don't have a residual actor or coord module.
            m, _ = build_transferred_policy(path, TransferSpec(twohot_critic=True))
            scalar, _ = build_transferred_policy(path)
            args = data["obs"], data["hidden"][0], data["privileged"], data["start"]
            out = m(*args, return_bins=True)
            for a,b in zip(out[:3], scalar(*args)[:3]):
                self.assertTrue(torch.equal(a,b))
            self.assertEqual(out[5].shape, (7,4,101))
            loss = m.critic[-1].loss(out[5], data["returns"], data["active"].bool())
            loss.backward()
            self.assertIsNone(m.rnn.weight_ih_l0.grad)
            opt = torch.optim.Adam(m.parameters(), lr=1e-4)
            with self.assertRaises(ValueError):
                ppo_update_step(m,opt,data,PPOConfig())
            cfg = PPOConfig(epochs=1, clip_v=None, target_kl=None)
            stats = ppo_update_step(m,opt,data,cfg,RunningReturnNormalizer())
            self.assertGreater(stats["updates"], 0)
            self.assertGreater(stats["critic_grad_norm"], 0)
            save_ally_mdn_ckpt(path,m)
            restored,_ = load_ally_mdn_ckpt(path)
            self.assertTrue(torch.equal(restored(*args)[3],m(*args)[3]))

    def test_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ally, trace = root/"ally", root/"trace"
            ally.write_text("a")
            trace.write_text("t")
            sp = dict(seed=3, suite="s",opponent="x",teammate="y",link="w",side="red")
            context = dict(pool="pool", seed=3, schedule="full", files={"rules":"r"},
                           allies={"y":[str(ally),digest(ally)]})
            weights = {"base":["sha","legacy"]}
            row = dict(**sp, system="base",scheduled_ally_path=str(ally),ally_sha256=digest(ally),
                       trace_path=str(trace),trace_sha256=digest(trace),metrics={"finished":True})
            manifest = dict(systems=["base"],reuse_context=context,reuse_weights=weights)
            for k,v in dict(manifest=manifest,specs=[sp],episodes=[row]).items():
                (root/(k+".json")).write_text(json.dumps(v))
            seal(root)
            self.assertEqual(len(reuse(root,context,weights,[sp])),1)
            for k in context:
                with self.assertRaises(ValueError):
                    reuse(root,{**context,k:None},weights,[sp])
            for identity in (["sha","direct"],["new","legacy"]):
                self.assertFalse(reuse(root,context,{"base":identity},[sp]))
            self.assertFalse(reuse(root,context,weights,[dict(sp,chassis_perturb=True)]))
            for file in (ally,trace,root/"episodes.json"):
                old = file.read_bytes()
                file.write_text("bad")
                with self.assertRaises(ValueError):
                    reuse(root,context,weights,[sp])
                file.write_bytes(old)

    def test_duration(self):
        import numpy as np
        from rm_rl.ally_coord7.options import option_targets
        x = lambda v: np.array(v,dtype=np.float32)[:,None]
        batch = dict(reward=x([1,2,3,4,5]), value=x([0,0,6,0,0]), active=x([1]*5),
                     start=x([1,0,0,0,1]), done=x([0,0,0,1,0]), mode_dec=x([1,0,1,0,1]))
        np.testing.assert_allclose(option_targets(batch,[8],.5),x([3.5,5,5,4,9]))
        batch["active"][1] = 0
        self.assertEqual(option_targets(batch,[8],.5)[0,0],1)
        batch["start"][3] = 1
        self.assertEqual(option_targets(batch,[8],.5)[2,0],3)

    def test_option_update(self):
        from rm_rl.ally_coord7.options import early_stop
        base, data = core.CoreTest().rollout()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"options.pt"
            save_ally_mdn_ckpt(path,base)
            for q,term in ((False,False),(True,False),(True,True)):
                spec = TransferSpec(duration_credit=True, option_value=q, learned_termination=term)
                m,_ = build_transferred_policy(path,spec)
                zeros = torch.zeros_like(data["active"])
                data.update(gate_lp=zeros-1.4, old_pi=torch.ones(7,4,4)/4,
                            option_target=torch.randn_like(zeros),previous=data["comp"],
                            eligible=1-data["mode_dec"],terminate=zeros,term_lp=zeros-.6)
                opt = torch.optim.Adam(m.parameters(), lr=.001)
                stats = ppo_update_step(m,opt,data,PPOConfig(epochs=1, target_kl=None, chunk_len=3))
                self.assertGreater(stats["updates"],0)
                self.assertTrue(all(p.isfinite().all() for p in m.parameters()))
                if q:
                    self.assertGreater(m.option_q[-1].weight.norm(),0)
                if term:
                    self.assertGreater(m.termination[-1].weight.norm(),0)
                    with torch.no_grad():
                        m.termination[-1].bias.fill_(5)
                new = Path(tmp)/"new.pt"
                save_ally_mdn_ckpt(new,m)
                restored,_ = load_ally_mdn_ckpt(new)
                self.assertEqual(restored.option_value,q)
                self.assertTrue(restored.duration_credit)
                for left in (0,9,10,12):
                    self.assertEqual(early_stop(restored,torch.zeros(374),0,left,12),term and left==9)

    def test_ramp(self):
        from scripts.arena.train_tunnel_forward7 import ramp_penalty
        self.assertEqual([ramp_penalty(.05, i, 4) for i in (0,2,4,6)], [0.,.025,.05,.05])
        self.assertEqual(ramp_penalty(.05, 0, 0), .05)
