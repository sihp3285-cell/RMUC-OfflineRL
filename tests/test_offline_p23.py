import unittest

import torch
from rm_rl.ally_coord7.offline_p2 import HybridHead, replay
from rm_rl.ally_coord7.offline_p3 import PeerAttention, TwoHotValue


class OfflineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_schedule_resume(self):
        rows = [dict(phase="critic_warmup")] + [
            dict(phase="ppo", steps=i, early_stopped=False, approx_kl=.001,
                 mode_mi=.01, h_cond=.3, updates=1) for i in range(20)]
        part = replay(rows[:8])
        resumed = replay(rows[8:], state=part["next_state"])
        full = replay(rows)
        self.assertEqual(len(full["history"]), 20)
        self.assertEqual(full["next_state"], resumed["next_state"])
        self.assertEqual(full["next_state"]["lr_scale"], 1.25)
        self.assertEqual(replay(rows,"fixed")["next_state"]["mi_scale"], 1.)
        with self.assertRaises(ValueError):
            replay([], "fixed", state=part["next_state"])

    def test_hybrid_replay(self):
        head = HybridHead(8, [[0,0],[1,1],[2,2]], .5)
        x = torch.randn(5,4,8)
        mask = torch.ones(5,4,3,dtype=torch.bool)
        mask[...,1] = False
        point, idx, latent, logp = head(x,mask)
        self.assertFalse((idx==1).any())
        self.assertLessEqual((point-head.anchors[idx]).abs().max(),.5)
        again = head(x,mask,action=(idx,latent))
        torch.testing.assert_close(again[-1],logp)
        (-again[-1].mean()).backward()
        self.assertTrue(head.head.weight.grad.isfinite().all())
        self.assertEqual(head.head.weight.grad[5:10].abs().sum(),0)
        with self.assertRaises(ValueError):
            head(x,mask,action=(torch.ones_like(idx),latent))
        mask[0,0] = False
        with self.assertRaises(ValueError):
            head(x,mask)

    def test_deterministic_and_restore(self):
        a = HybridHead(8, [[0,0],[1,1]], .5)
        b = HybridHead(8, [[1,2],[3,4]], .2)
        b.load_state_dict(a.state_dict())
        x, m = torch.randn(3,8), torch.ones(3,2,dtype=torch.bool)
        torch.testing.assert_close(a(x,m,deterministic=True),b(x,m,deterministic=True))

    def test_attention_mask_and_identity(self):
        a = PeerAttention()
        x = torch.randn(4,2,48)
        m = torch.ones(4,2,3,dtype=torch.bool)
        m[0] = False
        m[...,2] = False
        self.assertTrue(torch.equal(a(x,m),x))
        with torch.no_grad():
            a.attn.out_proj.weight.copy_(torch.eye(16))
        y = a(x,m)
        self.assertTrue(torch.equal(y[0],x[0]))
        altered = x.clone()
        altered[...,32:] += 100
        torch.testing.assert_close(a(altered,m)[...,:32],y[...,:32])
        y.square().mean().backward()
        self.assertTrue(all(p.grad.isfinite().all() for p in a.parameters()))

    def test_two_hot(self):
        v = TwoHotValue(6, bins=31, limit=5)
        y = torch.tensor([-1e20,-20.,-1.,0.,2.,1e20])
        labels = v.targets(y)
        torch.testing.assert_close(labels.sum(-1),torch.ones_like(y))
        self.assertTrue(((labels>0).sum(-1)<=2).all())
        torch.testing.assert_close(v.decode(labels.log()),y.clamp(-147.41316,147.41316),
                                   atol=1e-4,rtol=1e-5)

    def test_critic_isolation(self):
        v = TwoHotValue(6)
        x = torch.randn(4,3,4,requires_grad=True)
        logits = v(x,torch.randn(4,3,2))
        y = torch.randn(4,3)
        y[0] = float("nan")
        active = torch.isfinite(y)
        self.assertEqual(v.loss(logits,y,torch.zeros_like(active)).item(),0.)
        v.loss(logits,y,active).backward()
        self.assertIsNone(x.grad)
        self.assertTrue(v.head.weight.grad.isfinite().all())
        with self.assertRaises(ValueError):
            v.targets(y)

    def test_peer_validity(self):
        from rm_rl.ally_coord7.model import SELF_X, FIELD_INDEX, PEERS
        from rm_rl.ally_coord7.offline_p3 import peer_mask
        base = torch.ones(2, 334)
        base[:,2::3] = 0
        base[0, SELF_X+1] = 0
        base[1,3*FIELD_INDEX[f"ally.{PEERS[1]}.hp"]] = 0
        self.assertEqual(peer_mask(base).tolist(), [[False]*3,[True,False,True]])
