import math
import unittest

import torch

from rm_rl.ally_coord7.model import AllyAwareMDNPolicy
from rm_rl.ally_coord7.ppo_core import PPOConfig, hierarchical_log_prob, ppo_update_step
from rm_rl.ally_coord7.schedule import AdaptivePPOScheduler


class ScheduleTest(unittest.TestCase):
    def test_feedback_and_resume(self):
        base = (1e-4, .003, .05, .05)
        stats = dict(approx_kl=.1, early_stopped=False, mode_mi=.001, h_cond=.1)
        fixed = AdaptivePPOScheduler()
        fixed.step(stats)
        self.assertEqual(fixed.values(*base), base)
        sched = AdaptivePPOScheduler("adaptive")
        sched.step(stats)
        self.assertLess(sched.lr_scale, 1.)
        previous = sched.lr_scale
        sched.step(dict(stats, early_stopped=True, approx_kl=0.))
        self.assertLess(sched.lr_scale, previous)
        for _ in range(200):
            sched.step(stats)
        self.assertEqual(sched.lr_scale, .25)
        for _ in range(200):
            sched.step(dict(stats, approx_kl=.001))
        lr, ent, bal, cond = sched.values(*base)
        self.assertEqual(lr, 1.25*base[0])
        self.assertTrue(base[1] < ent <= 2*base[1])
        self.assertTrue(base[2] < bal <= 2*base[2])
        self.assertEqual(bal, cond)
        other = AdaptivePPOScheduler()
        other.load_state_dict(sched.state_dict())
        for item in (sched, other):
            item.step(stats)
        self.assertEqual(other.state_dict(), sched.state_dict())

    def test_synthetic_updates(self):
        model = AllyAwareMDNPolicy(torch.zeros(3,30,56), [], hidden=16, dense=True)
        opt = torch.optim.Adam(model.parameters(), lr=1e-5)
        scheduler = AdaptivePPOScheduler("adaptive")
        for _ in range(2):
            obs, priv = torch.zeros(3,2,374), torch.zeros(3,2,model.privileged_dim)
            hidden = torch.zeros(3,2,16)
            start = torch.zeros(3,2)
            active = torch.ones_like(start)
            comp = torch.zeros_like(start, dtype=torch.long)
            with torch.no_grad():
                logits, mu, logs, value, _ = model.forward_mdn(obs, hidden[0], priv, start)
                action = mu[...,0,:].clone()
                lp = hierarchical_log_prob(logits, mu, logs, action, comp, active.bool())
            batch = dict(obs=obs, privileged=priv, hidden=hidden, start=start, action=action,
                         comp=comp, mode_dec=active, logp=lp, old_values=value, returns=active,
                         advantages=torch.randn_like(active), active=active)
            lr, ent, bal, cond = scheduler.values(1e-5, .003, .05, .05)
            opt.param_groups[0]["lr"] = lr
            cfg = PPOConfig(epochs=1, chunk_len=3, ent_coef=ent, bal_coef=bal, cond_ent_penalty=cond)
            stats = ppo_update_step(model, opt, batch, cfg)
            self.assertGreater(stats["updates"], 0)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()))
            scheduler.step(stats)
