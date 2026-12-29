import math
import unittest

import torch

from rm_rl.ally_coord7.model import AllyAwareMDNPolicy
from rm_rl.ally_coord7.ppo_core import (
    PPOConfig, RunningReturnNormalizer, clipped_value_loss,
    hierarchical_log_prob, ppo_update_step,
)


class CoreTest(unittest.TestCase):
    def test_streaming(self):
        norm = RunningReturnNormalizer()
        norm.update(torch.tensor([1., 3., float("nan")]), torch.tensor([1, 1, 0]))
        norm.update(torch.tensor([5.]))
        self.assertEqual(norm.count.item(), 3)
        self.assertAlmostEqual(norm.std.item(), math.sqrt(8 / 3))
        self.assertEqual(norm.normalize(torch.tensor(3.)).item(), 0.)

    def test_value_clip_and_outlier(self):
        v = torch.tensor([3.], requires_grad=True)
        zero = torch.zeros_like(v)
        loss = clipped_value_loss(v, zero, torch.tensor([4.]), PPOConfig())
        self.assertAlmostEqual(loss.item(), 3.3, places=5)
        loss = clipped_value_loss(v, zero, torch.tensor([1e20]), PPOConfig())
        loss.backward()
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(v.grad).all())

    def test_hold_density(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        mu = torch.zeros(2, 4, 2)
        lp = hierarchical_log_prob(logits, mu, mu, mu[:, 0], torch.tensor([2, 2]),
                                   torch.tensor([True, False]))
        self.assertAlmostEqual((lp[1] - lp[0]).item(), math.log(4), places=5)
        lp.sum().backward()
        self.assertEqual(logits.grad[1].abs().sum(), 0.)

    def rollout(self):
        torch.manual_seed(7)
        model = AllyAwareMDNPolicy(torch.zeros(3, 30, 56), [], dense=True, hidden=16)
        t, b = 7, 4
        obs = torch.randn(t, b, 374)
        priv = torch.randn(t, b, model.privileged_dim)
        start = torch.zeros(t, b)
        start[4, 1] = 1
        comp = torch.arange(b).expand(t, b)
        dec = start.clone()
        dec[0] = 1
        h = torch.randn(b, model.hidden)
        states, outputs = [], []
        with torch.no_grad():
            for i in range(t):
                states.append(h)
                *out, h = model.forward_mdn(obs[i:i+1], h, priv[i:i+1], start[i:i+1])
                outputs.append(out)
            logits, mu, logs, values = [torch.cat(x) for x in zip(*outputs)]
            action = torch.randn(t, b, 2) * .1
            lp = hierarchical_log_prob(logits, mu, logs, action, comp, dec)
        data = dict(obs=obs, privileged=priv, hidden=torch.stack(states), start=start,
                    action=action, comp=comp, mode_dec=dec, logp=lp, old_values=values,
                    returns=torch.randn(t, b), advantages=torch.randn(t, b), active=torch.ones(t, b))
        data["active"][2, 0] = 0
        data["returns"][2, 0] = float("nan")
        data["returns"][1, 0] = 1e8
        return model, data

    def test_chunks_and_modes(self):
        model, data = self.rollout()
        norm = RunningReturnNormalizer()
        bias = model.mdn.projection.bias
        before = bias.detach().clone()
        cfg = PPOConfig(epochs=2, chunk_len=3, minibatch_chunks=5)
        stats = ppo_update_step(model, torch.optim.Adam(model.parameters(), lr=1e-5),
                                data, cfg, norm)
        self.assertTrue(set("policy_loss value_loss raw_value_mse approx_kl clip_frac entropy mode_balance_loss grad_norm early_stopped".split()) <= stats.keys())
        self.assertTrue(all(math.isfinite(x) for x in stats.values()))
        self.assertFalse(stats["early_stopped"])
        self.assertEqual(stats["samples"], 54)
        self.assertEqual(stats["updates"], 6)
        self.assertEqual(norm.count, 27)
        self.assertLess(stats["value_loss"], 1.)
        self.assertGreater(stats["raw_value_mse"], 1e12)
        self.assertTrue(((bias - before)[::5].abs() > 0).all())
        self.assertTrue(torch.isfinite(model.rnn.weight_hh_l0.grad).all())

    def test_replay_and_stop(self):
        model, data = self.rollout()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        cfg = PPOConfig(epochs=1, chunk_len=3, minibatch_chunks=2)
        stats = ppo_update_step(model, opt, data, cfg)
        self.assertLess(stats["approx_kl"], 1e-9)
        data["logp"] += 2
        stats = ppo_update_step(model, opt, data, cfg)
        self.assertTrue(stats["early_stopped"])
        self.assertEqual(stats["updates"], 0)
        data["active"].zero_()
        self.assertEqual(ppo_update_step(model, opt, data, cfg)["samples"], 0)


class ToyPolicy(torch.nn.Module):
    """Two observed states, four choices, scalar value and independent action mean."""
    def __init__(self, log_std=0.):
        super().__init__()
        self.gate = torch.nn.Linear(1, 4, bias=False)
        self.critic = torch.nn.Linear(1, 1, bias=False)
        self.mean = torch.nn.Parameter(torch.zeros(2))
        self.log_std = log_std
        torch.nn.init.zeros_(self.gate.weight)
        torch.nn.init.zeros_(self.critic.weight)

    def forward_mdn(self, obs, hidden, privileged, starts):
        x = obs[..., :1]
        mu = self.mean.expand(*x.shape[:2], 4, 2)
        return self.gate(x), mu, torch.full_like(mu, self.log_std), self.critic(x).squeeze(-1), hidden

    @torch.no_grad()
    def collect(self, steps=12):
        state = torch.tensor([-1., 1.]).repeat(64).expand(steps, -1)
        obs = torch.zeros(*state.shape, 374)
        obs[..., 0] = state
        h = torch.zeros_like(state)[..., None]
        dec = torch.zeros_like(state)
        dec[0] = 1
        logits, mu, logs, v, _ = self.forward_mdn(obs, h[0], h, dec)
        comp = torch.distributions.Categorical(logits=logits[0]).sample().expand_as(state)
        action = mu[..., 0, :] + torch.randn_like(mu[..., 0, :]) * math.exp(self.log_std)
        lp = hierarchical_log_prob(logits, mu, logs, action, comp, dec)
        reward = (comp == (state > 0).long()).float()
        return dict(obs=obs, hidden=h, privileged=h, mode_dec=dec, start=dec,
                    active=torch.ones_like(state), comp=comp, action=action, logp=lp,
                    returns=reward, advantages=reward - v, old_values=v)


class OptimizationTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.set_num_threads(1)
        torch.manual_seed(34)

    def test_two_state_specialization(self):
        model = ToyPolicy()
        opt = torch.optim.Adam(model.parameters(), lr=.1)
        cfg = PPOConfig(epochs=1, minibatch_chunks=128, mode_loss_scale=12.,
                        bal_coef=.1, cond_ent_penalty=.1)
        for i in range(40):
            stats = ppo_update_step(model, opt, model.collect(), cfg)
            if i == 0:
                self.assertLess(stats["mode_mi"], 1e-5)
            if i >= 35:
                self.assertGreater(stats["mode_mi"], .35)
                self.assertEqual(model.gate(torch.tensor([[-1.], [1.]])).argmax(-1).tolist(), [0, 1])

    def test_separate_clipping(self):
        model = ToyPolicy(log_std=-10.)
        opt = torch.optim.SGD(model.parameters(), lr=.25)
        cfg = PPOConfig(epochs=1, minibatch_chunks=128, critic_max_grad_norm=.2)
        for i in range(20):
            data = model.collect(1)
            data["returns"] = data["obs"][..., 0]
            data["advantages"] = (data["action"][..., 0] - model.mean[0].detach()).sign()
            stats = ppo_update_step(model, opt, data, cfg)
            if i == 0:
                self.assertGreater(stats["actor_grad_norm"], 1000.)
                self.assertAlmostEqual(stats["critic_grad_norm"], .5, places=5)
                self.assertAlmostEqual(model.critic.weight.grad.norm().item(), .2, places=5)
                self.assertAlmostEqual(model.mean.grad.norm().item(), .5, places=5)
        target = data["returns"]
        pred = model.critic(data["obs"][..., :1]).squeeze(-1)
        ev = 1 - (pred - target).var() / target.var()
        self.assertGreater(ev.item(), .95)

    def test_score_scaling_preserves_density(self):
        logits = torch.zeros(2, 4, requires_grad=True)
        mu = torch.zeros(2, 4, 2, requires_grad=True)
        args = (logits, mu, torch.zeros_like(mu), torch.ones(2, 2),
                torch.tensor([0, 1]), torch.tensor([True, False]))
        lp = hierarchical_log_prob(*args)
        boosted = hierarchical_log_prob(*args, mode_loss_scale=12.)
        torch.testing.assert_close(lp, boosted)
        g, a = torch.autograd.grad(lp.sum(), (logits, mu))
        g2, a2 = torch.autograd.grad(boosted.sum(), (logits, mu))
        torch.testing.assert_close(g2, 12 * g)
        torch.testing.assert_close(a2, a)

    def test_no_renewal_skips_gate_losses(self):
        model = ToyPolicy()
        data = model.collect()
        data["mode_dec"].zero_()
        with torch.no_grad():
            data["logp"] = hierarchical_log_prob(
                *model.forward_mdn(data["obs"], None, None, None)[:3],
                data["action"], data["comp"], data["mode_dec"])
        cfg = PPOConfig(epochs=1, minibatch_chunks=128, bal_coef=.3, cond_ent_penalty=.5)
        stats = ppo_update_step(model, torch.optim.SGD(model.parameters(), lr=.1), data, cfg)
        self.assertEqual(stats["updates"], 1)
        for key in ("h_cond", "h_marg", "mode_mi", "mode_balance_loss"):
            self.assertEqual(stats[key], 0.)
        self.assertEqual(model.gate.weight.grad.abs().sum(), 0.)


class RolloutBalanceTest(unittest.TestCase):
    def test_gradient(self):
        from rm_rl.ally_coord7.ppo_core import _entropy_balance
        x = torch.randn(7,4,requires_grad=True)
        p = x.softmax(-1).mean(0)
        exact = (p * (4*p).log()).sum()
        local = 0.
        for part in x.split(3):
            n = len(part)
            balance = _entropy_balance(part, torch.zeros(n,4,2), torch.zeros(n,dtype=torch.long),
                                       torch.ones(n,dtype=torch.bool), p.detach())[1]
            local = local + balance * n / len(x)
        torch.testing.assert_close(local, exact)
        torch.testing.assert_close(torch.autograd.grad(local,x)[0], torch.autograd.grad(exact,x)[0])

    def test_epoch_reference(self):
        from rm_rl.ally_coord7.ppo_core import _rollout_marginal
        model, data = CoreTest().rollout()
        data["mode_dec"][2,0] = 1
        cfg = PPOConfig(balance_scope="rollout", epochs=1, chunk_len=3, minibatch_chunks=3)
        p = _rollout_marginal(model,data,cfg)
        self.assertFalse(p.requires_grad)
        torch.testing.assert_close(p, _rollout_marginal(model,data,PPOConfig(chunk_len=7)))
        opt = torch.optim.Adam(model.parameters(), lr=1e-5)
        stats = ppo_update_step(model,opt,data,cfg)
        self.assertGreater(stats["updates"],0)
        self.assertTrue(math.isfinite(stats["mode_balance_loss"]))
        data["active"].zero_()
        self.assertIsNone(_rollout_marginal(model,data,cfg))
        self.assertEqual(ppo_update_step(model,opt,data,cfg)["updates"],0)
