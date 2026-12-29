"""Read-only renewal diagnostics. Dwell and damage are proxies, not collision labels."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .mode_diag import load_sequence
from .model import load_ally_mdn_ckpt
from .options import early_stop


@torch.inference_mode()
def measure(checkpoint, directory):
    model, meta = load_ally_mdn_ckpt(checkpoint)
    hold = int(meta.get("mode_hold_ticks", 6))
    logits, states = [], []
    for path in sorted(Path(directory).glob("*.npz")):
        s = load_sequence(path)
        h = torch.zeros(1,model.hidden)
        left = 0
        for i, row in enumerate(s["obs374"]):
            if not s["chase_active"][i]:
                left = 0
                h.zero_()
                continue
            if s["mdn_reset"][i] or s["rnn_reset"][i]:
                h.zero_()
                left = 0
            x = torch.tensor(row)[None,None]
            pi, _, _, _, h = model.forward_mdn(x,h)
            if not left or early_stop(model,x,mode,left,hold):
                mode = int(pi.argmax())
                left = hold
                logits.append(pi[0,0].double())
                states.append(row[-4:-2])
            left -= 1
    if not logits:
        raise ValueError("no active renewals")
    z = torch.stack(logits)
    rate, dwell = np.stack(states).T
    bias = z.mean(0)
    gap = z[:,0] - z[:,1:].amax(1)
    groups = {}
    for key, mask in dict(all=dwell>=0, dwell10=dwell>=.5, damage=rate>=.1,
                          quiet=(dwell<.5)&(rate<.1)).items():
        groups[key] = dict(n=int(mask.sum()), mean_margin=float(gap[mask].mean()) if mask.any() else None)
    return dict(groups=groups, counts=z.argmax(1).bincount(minlength=4).tolist(),
                centered=(z-bias).argmax(1).bincount(minlength=4).tolist(),
                centered_bias=(bias-bias.mean()).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("directory")
    print(json.dumps(measure(**vars(parser.parse_args()))))
