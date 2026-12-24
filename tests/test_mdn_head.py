"""Synthetic density estimation tests, independent of Arena."""
import unittest

import torch
from torch.distributions import Categorical, Independent, MixtureSameFamily, Normal

from rm_rl.tactical_diversity7.mdn_head import MDN2DHead


class MDNTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_shapes_gradients_and_density(self):
        for shape in [(7,), (5, 7)]:
            head = MDN2DHead(8, 4, -.2, .2).double()
            x = torch.randn(*shape, 8, dtype=torch.double, requires_grad=True)
            logits, mu, logs = head(x)
            self.assertEqual(logits.shape, (*shape, 4))
            self.assertEqual(mu.shape, (*shape, 4, 2))
            self.assertEqual(logs.shape, mu.shape)
            self.assertTrue((logs.abs() <= .2).all())
            y = torch.randn(*shape, 2, dtype=torch.double)
            ref = MixtureSameFamily(Categorical(logits=logits),
                                    Independent(Normal(mu, logs.exp()), 1))
            torch.testing.assert_close(head.log_prob(logits, mu, logs, y), ref.log_prob(y))
            head.nll_loss(logits, mu, logs, y)["loss"].backward()
            for tensor in (x, *head.parameters()):
                self.assertTrue(torch.isfinite(tensor.grad).all())

    def test_mask_and_extremes(self):
        head = MDN2DHead(2)
        logits = torch.tensor([[1000., -1000., 0.]] * 2, requires_grad=True)
        mu = torch.zeros(2, 3, 2, requires_grad=True)
        logs = torch.full_like(mu, -3., requires_grad=True)
        y = torch.tensor([[100., -100.], [torch.nan, torch.nan]])
        stats = head.nll_loss(logits, mu, logs, y, torch.tensor([True, False]))
        self.assertTrue(all(torch.isfinite(v).all() for v in stats.values()))
        torch.testing.assert_close(stats["nll"], -head.log_prob(logits, mu, logs, y)[0])
        stats["loss"].backward()
        for tensor in (logits, mu, logs):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertEqual(tensor.grad[1].count_nonzero(), 0)
        with self.assertRaises(ValueError):
            head.nll_loss(logits, mu, logs, y, torch.zeros(2))

    def test_bimodal_fit(self):
        head = MDN2DHead(4)
        opt = torch.optim.Adam(head.parameters(), lr=.04)
        x = torch.ones(64, 4)
        peaks = torch.tensor([[-4., 4.], [4., -4.]])
        y = peaks.repeat(32, 1)
        for _ in range(250):
            loss = head.nll_loss(*head(x), y)["loss"]
            opt.zero_grad()
            loss.backward()
            opt.step()
        logits, mu, logs = head(x[:1])
        action, _, idx = head.sample(logits, mu, logs, deterministic=True)
        torch.testing.assert_close(idx, logits.argmax(-1))
        torch.testing.assert_close(action, mu[0, idx])
        self.assertLess(torch.cdist(action, peaks).min().item(), .35)
        self.assertGreater(action.norm().item(), 3.)
        # Both peaks must carry probability mass, even if only one is selected.
        nearby = torch.cdist(peaks, mu[0]) < .35
        mass = (nearby * logits.softmax(-1)).sum(-1)
        self.assertTrue((mass > .3).all(), mass)

    def test_sampling_and_entropy(self):
        head = MDN2DHead(6)
        logits, mu, logs = head(torch.zeros(9, 4, 6))
        action, logp, idx = head.sample(logits, mu, logs)
        self.assertEqual(action.shape, (9, 4, 2))
        self.assertEqual(idx.shape, (9, 4))
        self.assertEqual(logp.shape, idx.shape)
        self.assertFalse(action.requires_grad)
        recomputed = head.log_prob(logits, mu, logs, action)
        self.assertLess((logp - recomputed).abs().max().item(), 1e-5)
        entropy = head.approx_entropy(logits, mu, logs)
        self.assertEqual(entropy.shape, idx.shape)
        self.assertTrue((entropy > 0).all())
        expected = Categorical(logits=logits).entropy() + (
            logits.softmax(-1) * Normal(mu, logs.exp()).entropy().sum(-1)).sum(-1)
        torch.testing.assert_close(entropy, expected)
        entropy.mean().backward()
        grad = head.projection.bias.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.norm().item(), 0.)

    def test_highest_weight_mean_and_regularizer(self):
        head = MDN2DHead(2, num_components=2)
        logits = torch.tensor([[.49, .51], [.8, .2]]).log()
        mu = torch.tensor([[[-4., 4.], [4., -4.]]]).expand(2, -1, -1)
        logs = torch.zeros_like(mu)
        action, logp, idx = head.sample(logits, mu, logs, deterministic=True)
        torch.testing.assert_close(idx, torch.tensor([1, 0]))
        torch.testing.assert_close(action, mu[0].flip(0))
        stats = head.nll_loss(logits, mu, logs, action, pi_entropy_coef=.1)
        torch.testing.assert_close(stats["loss"], -logp.mean() - .1 * stats["pi_entropy"])

    def test_initial_centers_and_checkpoint_compatibility(self):
        centers = [(-2., 1.), (0., -2.), (2., 1.)]
        old = MDN2DHead(5)
        head = MDN2DHead(5, init_mu=centers)
        _, means, _ = head(torch.zeros(1, 5))
        torch.testing.assert_close(means[0], torch.tensor(centers))
        head.load_state_dict(old.state_dict(), strict=True)
        x = torch.randn(4, 5)
        torch.testing.assert_close(head(x), old(x))
        for invalid in (centers[:2], [(0., float("nan"))] * 3):
            with self.assertRaises(ValueError):
                MDN2DHead(5, init_mu=invalid)

    def test_balance_masks_and_gradients(self):
        head = MDN2DHead(5, num_components=2)
        probs = torch.tensor([[[.9, .1], [.8, .2]], [[.4, .6], [.1, .9]]])
        logits = probs.log().requires_grad_()
        mu = torch.zeros(2, 2, 2, 2)
        y = torch.zeros(2, 2, 2)
        mask = torch.tensor([[True, True], [True, False]])
        y[~mask] = torch.nan
        out = head.nll_loss(logits, mu, mu, y, mask, balance_coef=.4)
        expected = (.5 / torch.tensor([.7, .3])).log().mean()
        torch.testing.assert_close(out["balance_loss"], expected)
        torch.testing.assert_close(out["argmax_comp_dist"], torch.tensor([2/3, 1/3]))
        base = head.nll_loss(logits, mu, mu, y, mask)
        torch.testing.assert_close(out["loss"], base["loss"] + .4 * expected)
        out["balance_loss"].backward()
        self.assertEqual(logits.grad[~mask].count_nonzero(), 0)
        self.assertTrue((logits.grad[mask][:, 0] > 0).all())
        full = head.nll_loss(logits, mu, mu, torch.zeros_like(y))
        torch.testing.assert_close(full["argmax_comp_dist"], torch.tensor([.5, .5]))
        torch.testing.assert_close(full["balance_loss"],
                                   (.5 / torch.tensor([.55, .45])).log().mean())
        uniform = head.nll_loss(torch.zeros_like(logits), mu, mu, torch.zeros_like(y))
        torch.testing.assert_close(uniform["balance_loss"], torch.tensor(0.))
        torch.testing.assert_close(uniform["argmax_comp_dist"], torch.tensor([1., 0.]))

    def test_imbalanced_three_cluster_sequences(self):
        centers = torch.tensor([[-3., 1.], [0., -3.], [3., 1.]])
        head = MDN2DHead(2, init_mu=centers.tolist())
        opt = torch.optim.Adam(head.parameters(), lr=.04)

        def dataset():
            labels = torch.tensor([0] * 12 + [1] * 5 + [2] * 3)
            labels = labels[torch.randperm(20)].view(5, 4)
            x = centers[labels] / 3 + .06 * torch.randn(5, 4, 2)
            y = centers[labels] + .12 * torch.randn_like(x)
            return x, y

        x, y = dataset()
        test_x, test_y = dataset()
        initial = head.nll_loss(*head(test_x), test_y)["nll"].item()
        for _ in range(150):
            out = head.nll_loss(*head(x), y, balance_coef=.2)
            opt.zero_grad()
            out["loss"].backward()
            opt.step()
        with torch.no_grad():
            params = head(test_x)
            stats = head.nll_loss(*params, test_y)
            action, _, idx = head.sample(*params, deterministic=True)
            rates = torch.bincount(idx.flatten(), minlength=3) / idx.numel()
            torch.testing.assert_close(stats["argmax_comp_dist"], rates)
            self.assertTrue((rates > .1).all(), rates)
            self.assertLess(stats["nll"].item(), initial - 1.)
            self.assertLess((action - test_y).norm(dim=-1).mean().item(), .5)
