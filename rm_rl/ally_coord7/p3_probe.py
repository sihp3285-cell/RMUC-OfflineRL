"""Isolated CPU ablations. No writes to production checkpoints or trainer imports."""
import argparse
import hashlib
import io
import json
import statistics
import time
from pathlib import Path

import torch
from torch import nn

from .model import AllyAwareMDNPolicy, load_ally_mdn_ckpt
from .offline_p3 import PeerAttention, TwoHotValue, peer_mask
from .mode_diag import load_sequence


class _BinnedLast(TwoHotValue):
    """Keep the existing critic trunk; replace only its scalar output layer."""
    def forward(self, features):
        return self.head(features)


class ProbePolicy(AllyAwareMDNPolicy):
    """One change per probe. Train only the new layer in scratch tests."""

    @classmethod
    def from_base(cls, path, variant, seed=0):
        if variant not in ("attention", "twohot"):
            raise ValueError("select one ablation")
        with torch.random.fork_rng(devices=[]):
            base, data = load_ally_mdn_ckpt(path)
            keys = ("hidden", "num_components", "dense", "privileged_dim",
                    "min_log_std", "max_log_std", "coord_mode", "gate_mlp", "critic_norm")
            model = cls(base.map_grid[0], data["polygons"], **{k: data[k] for k in keys if k in data})
            model.load_state_dict(base.state_dict(), strict=True)
            model.requires_grad_(False)
            model.variant = variant
            model.source_sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            torch.random.default_generator.manual_seed(seed)
            if variant == "attention":
                model.peer_update = PeerAttention()
            else:
                model.critic[-1] = _BinnedLast(model.critic[-1].in_features)
        return model.eval()

    @property
    def adapter(self):
        return self.peer_update if self.variant == "attention" else self.critic[-1]

    def peer_relations(self, base334):
        old = super().peer_relations(base334)
        if self.variant == "attention":
            return self.peer_update(old, peer_mask(base334))
        return old

    def with_logits(self, obs, hidden, privileged=None, starts=None):
        if privileged is not None:
            privileged = privileged.detach()
        gate, mu, logs, value, h = super().forward_mdn(obs, hidden, privileged, starts)
        bins = None
        if self.variant == "twohot" and value is not None:
            bins = value
            value = self.adapter.decode(bins)
        return (gate, mu, logs, value, h), bins

    def forward_mdn(self, obs, hidden, privileged=None, starts=None):
        if self.training and self.variant == "twohot" and privileged is not None:
            raise RuntimeError("twohot training requires with_logits and adapter.loss")
        return self.with_logits(obs, hidden, privileged, starts)[0]

    forward = forward_mdn

    def snapshot(self, optimizer):
        stream = io.BytesIO()
        torch.save(dict(schema="offline_p3_v1", source=self.source_sha, variant=self.variant,
                        adapter=self.adapter.state_dict(), optimizer=optimizer.state_dict(),
                        optimizer_type=type(optimizer).__qualname__), stream)
        return stream.getvalue()

    def restore(self, blob, optimizer):
        state = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
        if (state["schema"], state["source"], state["variant"], state["optimizer_type"]) != (
                "offline_p3_v1", self.source_sha, self.variant, type(optimizer).__qualname__):
            raise ValueError("incompatible probe snapshot")
        self.adapter.load_state_dict(state["adapter"], strict=True)
        optimizer.load_state_dict(state["optimizer"])


@torch.inference_mode()
def benchmark(path, sequence_dir, repeats=60):
    """Interleaved, single-step actor timing; no environment or controller overhead."""
    if repeats < 1:
        raise ValueError("repeats must be positive")
    base, _ = load_ally_mdn_ckpt(path)
    models = {"base": base, **{k: ProbePolicy.from_base(path, k) for k in ("attention", "twohot")}}
    inputs = []
    sequences = 0
    active = 0
    for file in sorted(Path(sequence_dir).glob("*.npz")):
        s = load_sequence(file)
        mask = s["chase_active"]
        if not mask.any():
            continue
        reset = s["rnn_reset"] | s["mdn_reset"]
        reset[0] = True
        reset[1:] |= ~mask[:-1]
        obs = torch.from_numpy(s["obs374"][mask])[:, None]
        starts = torch.from_numpy(reset[mask])[:, None]
        h = torch.zeros(1, base.hidden)
        ref = base(obs, h, starts=starts)
        for model in list(models.values())[1:]:
            torch.testing.assert_close(model(obs, h, starts=starts), ref, atol=0, rtol=0)
        sequences += 1
        active += len(obs)
        inputs.append((obs[:1], h, starts[:1]))
    if not inputs:
        raise ValueError("missing active sequences")
    samples = {k: [] for k in models}
    names = list(models)
    for i in range(repeats + 12):
        obs, h, starts = inputs[i % len(inputs)]
        for k in names:
            start = time.thread_time_ns()
            models[k](obs, h, starts=starts)
            elapsed = (time.thread_time_ns() - start) / 1e6
            if i >= 12:
                samples[k].append(elapsed)
        names = names[1:] + names[:1]
    size = lambda model: sum(p.numel() for p in model.parameters())
    return dict(sequences=sequences, active_steps=active, repeats=repeats,
                actor_thread_cpu_ms={k: dict(median=statistics.median(v), p90=sorted(v)[int(.9*len(v))],
                                  delta_parameters=size(models[k])-size(base)) for k,v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("sequence_dir", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(benchmark(args.checkpoint, args.sequence_dir), indent=2))
