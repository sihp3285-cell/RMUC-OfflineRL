import tempfile
import unittest
from pathlib import Path

import torch

from scripts.arena import train_tunnel_forward7 as train
from rm_rl.ally_coord7.model import AllyAwareMDNPolicy, save_ally_mdn_ckpt, load_ally_mdn_ckpt


class TrainSeedAttentionTest(unittest.TestCase):
    def test_episode_streams(self):
        cfg = dict(train_seed_start=123)
        old = [2800123 + 239*i for i in range(100)]
        for seed in ({}, dict(train_seed=20261224)):
            self.assertEqual([train.episode_seed({**cfg, **seed}, i) for i in range(100)], old)
        cfg.update(train_seed=20261228)
        first = train.episode_seed(cfg, 0)
        self.assertNotEqual(first % 239, old[0] % 239)
        self.assertEqual([train.episode_seed(cfg, i) for i in range(100)],
                         [first + 239*i for i in range(100)])

    def test_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            path = Path(tmp) / "old.pt"
            src = AllyAwareMDNPolicy(torch.zeros(3,30,56), [], hidden=16, dense=True)
            save_ally_mdn_ckpt(path, src)
            data = torch.load(path, weights_only=True)
            del data["peer_attention"]
            torch.save(data, path)
            old, _ = load_ally_mdn_ckpt(path)
            self.assertFalse(old.peer_attention)
            for k, v in src.state_dict().items():
                self.assertTrue(torch.equal(v, old.state_dict()[k]), k)
            base = train.build_v3_multiroute_model(path)
            model = train.build_v3_multiroute_model(path, peer_attention=True)
            for k, v in base.state_dict().items():
                self.assertTrue(torch.equal(v, model.state_dict()[k]), k)
            for k, _ in model.peer_update.named_parameters():
                self.assertIn("peer_update." + k, model.transfer_report["reset_keys"])
            x = torch.rand(5, 2, 374)
            x[..., 1:334:3] = 1
            x[..., 2:334:3] = 0
            x[0] = 0
            args = x, torch.zeros(2,16), torch.randn(5,2,model.privileged_dim), torch.zeros(5,2)
            out = model.train()(*args)
            for a, b in zip(base.train()(*args), out):
                self.assertTrue(torch.equal(a,b))
            opt = torch.optim.Adam(model.parameters())
            (out[0].square().mean() + out[1].square().mean()).backward()
            for p in model.peer_update.parameters():
                self.assertTrue(p.grad.isfinite().all())
            self.assertGreater(model.peer_update.attn.out_proj.weight.grad.norm().item(), 0)
            opt.step()
            save_ally_mdn_ckpt(path, model, train_seed=20261228)
            restored, meta = load_ally_mdn_ckpt(path)
            self.assertEqual(meta["train_seed"], 20261228)
            self.assertTrue(restored.peer_attention)
            with torch.no_grad():
                for a, b in zip(model.eval()(*args), restored(*args)):
                    self.assertTrue(torch.equal(a,b))
