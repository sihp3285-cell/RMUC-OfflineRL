"""Independent CPU prototypes for peer features and detached value estimation."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from .peer_attention import PeerAttention, peer_mask


class TwoHotValue(nn.Module):
    """Predict a categorical distribution on an evenly spaced symlog support."""
    def __init__(self, width, bins=101, limit=10.):
        super().__init__()
        if bins < 3 or not 0 < limit <= 80 or not math.isfinite(limit):
            raise ValueError("invalid support")
        self.register_buffer("support", torch.linspace(-limit, limit, bins))
        self.head = nn.Linear(width, bins)

    def forward(self, states, privileged):
        return self.head(torch.cat((states.detach(), privileged.detach()), -1))

    def targets(self, returns):
        y = returns.detach().float()
        if not torch.isfinite(y).all():
            raise ValueError("nonfinite return")
        s = self.support.float()
        z = (y.sign() * torch.log1p(y.abs())).clamp(s[0], s[-1])
        hi = torch.searchsorted(s, z).clamp(1, len(s)-1)
        frac = (z - s[hi-1]) / (s[hi] - s[hi-1])
        labels = z.new_zeros((*z.shape, len(s)))
        return labels.scatter_(-1, torch.stack((hi-1, hi), -1), torch.stack((1-frac, frac), -1))

    def decode(self, logits):
        z = logits.float().softmax(-1) @ self.support.float()
        return z.sign() * torch.expm1(z.abs())

    def loss(self, logits, returns, active):
        if active.dtype != torch.bool or active.shape != returns.shape or logits.shape != (*returns.shape, len(self.support)):
            raise ValueError("invalid value batch")
        selected = logits[active].float()
        if not selected.numel():
            return selected.sum()
        return F.cross_entropy(selected, self.targets(returns[active]))


@torch.inference_mode()
def check_identity(checkpoint, sequences):
    """Probe a private CPU copy only. Compare all active segments, including reset boundaries."""
    from .mode_diag import load_sequence
    from .model import load_ally_mdn_ckpt
    with torch.random.fork_rng(devices=[]):
        model, _ = load_ally_mdn_ckpt(checkpoint, device="cpu")
        attention = PeerAttention().eval()
    original = model.peer_relations

    def augmented(base):
        return attention(original(base), peer_mask(base))

    checked = 0
    for path in sequences:
        data = load_sequence(path)
        active = data["chase_active"]
        if not active.any():
            raise ValueError(f"no active frames: {path}")
        starts = data["mdn_reset"] | data["rnn_reset"]
        starts[0] = True
        starts[1:] |= ~active[:-1]
        obs = torch.from_numpy(data["obs374"][active])[:, None]
        reset = torch.from_numpy(starts[active])[:, None]
        h = torch.zeros(1, model.hidden)
        model.peer_relations = original
        reference = model(obs, h, starts=reset)
        model.peer_relations = augmented
        result = model(obs, h, starts=reset)
        for i in (0, 1, 2, 4):
            torch.testing.assert_close(reference[i], result[i], rtol=0, atol=0)
        checked += 1
    return checked


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence_dir", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    args = parser.parse_args()
    paths = sorted(args.sequence_dir.glob("*.npz"))
    if not paths:
        parser.error("no sequences")
    for path in args.checkpoints:
        print(path, check_identity(path, paths), "sequences matched")
