"""Residual attention over observable peer features only."""
import torch
from torch import nn

from rm_rl.continuous_scratch.model import SELF_X, SELF_Y
from rm_rl.waypoint.protocol27 import FIELD_INDEX
from .features import MAX_AGE, PEERS


class PeerAttention(nn.Module):
    """Residual attention over three 16-wide peer embeddings; zero-init preserves baseline."""
    def __init__(self, width=16, heads=2):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        nn.init.zeros_(self.attn.out_proj.weight)
        nn.init.zeros_(self.attn.out_proj.bias)

    def forward(self, flat, valid):
        if valid.shape != (*flat.shape[:-1], 3) or valid.dtype != torch.bool:
            raise ValueError("expected boolean [...,3] validity")
        tokens = flat.unflatten(-1, (3, self.attn.embed_dim)).reshape(-1, 3, self.attn.embed_dim)
        mask = valid.reshape(-1, 3)
        # Empty sets attend to a zero placeholder; discard the entire update below.
        safe = mask.clone()
        safe[:, 0] |= ~mask.any(-1)
        x = tokens.masked_fill(~mask[..., None], 0)
        delta, _ = self.attn(x, x, x, key_padding_mask=~safe, need_weights=False)
        return flat + delta.masked_fill(~mask[..., None], 0).reshape_as(flat)


def peer_mask(base):
    """Match peer_relations validity, including the observer's localization."""
    masks = []
    for slot in PEERS:
        x, y, hp = (3 * FIELD_INDEX[f"ally.{slot}.{k}"] for k in ("x", "y", "hp"))
        ok = base[..., hp] > 0
        for i in (x, y, hp):
            ok &= base[..., i + 2] <= MAX_AGE
        for i in (x, y, hp, SELF_X, SELF_Y):
            ok &= base[..., i + 1] > .5
        masks.append(ok)
    return torch.stack(masks, -1)
