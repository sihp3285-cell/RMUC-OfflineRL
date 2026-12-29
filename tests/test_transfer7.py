import json
from pathlib import Path
import tempfile
import unittest

import torch

from rm_rl.ally_coord7.model import AllyAwareMDNPolicy, decode_action, save_ally_mdn_ckpt
from rm_rl.ally_coord7.transfer import TransferSpec, build_transferred_policy, provenance


class TransferTest(unittest.TestCase):
    def test_partition_and_native_sources(self):
        with tempfile.TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            spec = TransferSpec()
            targets = []
            for gate in (False, True):
                src = AllyAwareMDNPolicy(torch.zeros(3, 30, 56), [], hidden=16,
                                         gate_mlp=gate, critic_norm=gate,
                                         coord_mode="absolute" if gate else "relative")
                path = Path(tmp) / f"{gate}.pt"
                save_ally_mdn_ckpt(path, src)
                before = torch.get_rng_state()
                model, report = build_transferred_policy(path, spec, 37)
                self.assertTrue(torch.equal(before, torch.get_rng_state()))
                params = dict(model.named_parameters())
                keys = sum((report[k+"_keys"] for k in ("inherited", "reset", "zeroed")), [])
                self.assertCountEqual(keys, params.keys())
                self.assertEqual(sum(report["parameter_counts"].values()), sum(p.numel() for p in params.values()))
                for key in report["inherited_keys"]:
                    self.assertTrue(torch.equal(params[key], src.state_dict()[key]), key)
                for key in report["zeroed_keys"]:
                    self.assertEqual(params[key].count_nonzero().item(), 0)
                self.assertIn("actor.weight", report["zeroed_keys"])
                for key in ("coord.weight", "peer_entity.0.weight", "mode_gate.0.weight",
                            "mdn.projection.weight", "critic.1.weight"):
                    self.assertIn(key, report["reset_keys"])
                latent = model.mdn.projection.bias.view(4, 5)[:, 1:3]
                torch.testing.assert_close(decode_action(latent, None, "absolute"), torch.tensor(spec.anchors_xy))
                targets.append(model.state_dict())
                other, info = build_transferred_policy(path, TransferSpec(reset_coord=False), 37)
                for key in ("coord.weight", "peer_entity.0.weight", "peer_entity.2.weight"):
                    self.assertIn(key, info["inherited_keys"])
                    self.assertTrue(torch.equal(other.state_dict()[key], src.state_dict()[key]))
            for key in report["reset_keys"]:
                self.assertTrue(torch.equal(targets[0][key], targets[1][key]), key)
            pool = Path(tmp) / "pool.json"
            pool.write_text("{}")
            json.dumps(provenance(pool, report))
