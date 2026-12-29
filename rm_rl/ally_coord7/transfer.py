"""CPU-only, seeded transfer of trusted legacy and native policy checkpoints."""
from dataclasses import asdict, dataclass
import hashlib
import math
from pathlib import Path

import torch

from .model import (AllyAwareMDNPolicy, FIELD_MIN, FIELD_MAX, SCHEMA,
                    load_ally_mdn_ckpt, migrate_from_chase_or_mdn)


@dataclass(frozen=True)
class TransferSpec:
    coord_mode: str = "absolute"
    critic_norm: bool = True
    gate_mlp: bool = True
    num_components: int = 4
    reset_coord: bool = True
    anchors_xy: tuple = ((18., 1.8), (18., 13.2), (14.2, 7.5), (10.8, 7.5))
    peer_attention: bool = False
    twohot_critic: bool = False
    option_value: bool = False
    duration_credit: bool = False
    learned_termination: bool = False


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance(pool_path, transfer_report):
    root = Path(__file__).resolve().parents[2]
    paths = [Path(__file__).with_name(name) for name in
             ("model.py", "peer_attention.py", "offline_p3.py", "options.py", "ppo_core.py", "transfer.py", "schedule.py")]
    paths += [root / "rm_rl/tunnel_sentry7/tunnel_planner.py",
              root / "scripts/arena/train_tunnel_forward7.py"]
    return dict(pool_path=str(Path(pool_path).resolve()), pool_sha256=_digest(pool_path),
                code_sha256={str(p.relative_to(root)): _digest(p) for p in paths},
                transfer_report=transfer_report)


@torch.no_grad()
def build_transferred_policy(src_ckpt, spec=TransferSpec(), init_seed=0):
    if spec.num_components < 1:
        raise ValueError("num_components must be positive")
    path = Path(src_ckpt)
    source_hash = _digest(path)
    generator = torch.Generator(device="cpu").manual_seed(init_seed)
    # Constructors use the default CPU generator. Isolate both and rewind
    # before the target so source module construction cannot affect it.
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(generator.get_state())
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("schema") == SCHEMA:
            source, _ = load_ally_mdn_ckpt(path)
        else:
            source, _ = migrate_from_chase_or_mdn(payload, num_components=spec.num_components)
        torch.set_rng_state(generator.get_state())
        model = AllyAwareMDNPolicy(
            source.map_grid[0].clone(), source.polygons, hidden=source.hidden,
            num_components=spec.num_components, dense=source.dense,
            min_log_std=-2.8, max_log_std=-.35, privileged_dim=source.privileged_dim,
            coord_mode=spec.coord_mode, critic_norm=spec.critic_norm, gate_mlp=spec.gate_mlp,
            peer_attention=spec.peer_attention, twohot_critic=spec.twohot_critic,
            option_value=spec.option_value, duration_credit=spec.duration_credit,
            learned_termination=spec.learned_termination)
        generator.set_state(torch.get_rng_state())

    groups = {"inherited": [], "reset": [], "zeroed": []}
    counts = dict.fromkeys(groups, 0)
    src = source.state_dict()
    for name, param in model.named_parameters():
        if name.startswith(("critic.", "mdn.", "mode_gate.", "peer_update.", "termination.", "option_q.")) or (
                spec.reset_coord and name.startswith(("coord.", "peer_entity."))):
            group = "reset"
        elif name.startswith("actor.") and spec.coord_mode == "absolute":
            group = "zeroed"
            param.zero_()
        elif name.startswith(("encoder.", "semantic.", "entity.", "relations.", "map_encoder.",
                              "rnn.", "coord.", "peer_entity.", "actor.")):
            group = "inherited"
            if name not in src or src[name].shape != param.shape:
                raise ValueError(f"incompatible parameter: {name}")
            param.copy_(src[name])
        else:
            raise ValueError(f"unclassified parameter: {name}")
        groups[group].append(name)
        counts[group] += param.numel()
    if sum(counts.values()) != sum(p.numel() for p in model.parameters()):
        raise RuntimeError("incomplete transfer partition")
    if spec.reset_coord:
        if hasattr(model, "coord"):
            model.coord.weight.normal_(0., .03, generator=generator)
        model.peer_entity[2].weight.normal_(0., .03, generator=generator)

    bias = model.mdn.projection.bias.view(spec.num_components, 5)
    weight = model.mdn.projection.weight.view(spec.num_components, 5, model.hidden)
    weight[:, 1:3].normal_(0., .04, generator=generator)
    bias[:, 3:].fill_(-1.15)
    priors = ((.18, -.45), (.18, .45), (.12, 0.), (-.32, 0.))
    if spec.coord_mode == "absolute":
        priors = spec.anchors_xy
    for i, xy in enumerate(priors[:spec.num_components]):
        if len(xy) != 2 or not all(map(math.isfinite, xy)):
            raise ValueError("invalid mode anchor")
        for j, value in enumerate(xy):
            if spec.coord_mode == "absolute":
                u = 2 * (value - FIELD_MIN[j]) / (FIELD_MAX[j] - FIELD_MIN[j]) - 1
                value = math.atanh(max(-.98, min(.98, u)))
            bias[i, j+1] = value
    if spec.gate_mlp:
        torch.nn.init.orthogonal_(model.mode_gate[0].weight, generator=generator)
        model.mode_gate[0].bias.zero_()
        model.mode_gate[2].weight.normal_(0., .12, generator=generator)
        model.mode_gate[2].bias.zero_()
    else:
        bias[:, 0].zero_()
        weight[:, 0].normal_(0., .08, generator=generator)
    report = dict(src_ckpt_sha256=source_hash, init_seed=init_seed, spec=asdict(spec),
                  parameter_counts=counts, **{k+"_keys": v for k,v in groups.items()})
    return model, report
