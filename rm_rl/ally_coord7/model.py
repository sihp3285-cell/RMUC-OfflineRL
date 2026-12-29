"""Time-first coordination policy with source-compatible action coordinates."""
from pathlib import Path

import numpy as np
import torch
from torch import nn

from rm_rl.continuous_scratch.model import SELF_X, SELF_Y, decode, decode_tensor
from rm_rl.tactical_diversity7.mdn_head import MDN2DHead
from rm_rl.tactical_diversity7.model import TacticalChasePolicy
from rm_rl.waypoint.protocol27 import FIELD_INDEX
from .peer_attention import PeerAttention, peer_mask
from .features import COORD_FIELDS, MAX_AGE, OBS_DIM_374, PEERS

SCHEMA = "ally_coord_mdn7_v1"


FIELD_MIN = (1.2, .8)
FIELD_MAX = (26.8, 14.2)


def decode_action(latent, obs, coord_mode="relative"):
    """Decode [..., 2] samples. Absolute coordinates are independent of localization."""
    if coord_mode == "relative":
        if torch.is_tensor(latent):
            return decode_tensor(latent, obs)
        return decode(latent, obs)
    if coord_mode != "absolute":
        raise ValueError(f"unknown coord_mode: {coord_mode}")
    if torch.is_tensor(latent):
        lo, hi = latent.new_tensor(FIELD_MIN), latent.new_tensor(FIELD_MAX)
        return torch.lerp(lo, hi, (latent.tanh() + 1) * .5).clamp(lo, hi)
    lo, hi = np.asarray(FIELD_MIN), np.asarray(FIELD_MAX)
    return (lo + (hi - lo) * ((np.tanh(latent) + 1) * .5)).astype(np.float32)


class AllyAwareMDNPolicy(TacticalChasePolicy):
    """Default relative-coordinate backbone. Dense 358 imports retain their own scale."""
    def __init__(self, grid, polygons, hidden=128, num_components=4, *,
                 dense=False, min_log_std=-3., max_log_std=-.4, privileged_dim=53,
                 coord_mode="relative", critic_norm=False, gate_mlp=False, peer_attention=False, twohot_critic=False,
                 option_value=False, learned_termination=False, duration_credit=False):
        super().__init__(grid, polygons, hidden)
        if coord_mode not in ("relative", "absolute"):
            raise ValueError(f"unknown coord_mode: {coord_mode}")
        self.coord_mode = coord_mode
        self.critic_norm = critic_norm
        self.gate_mlp = gate_mlp
        self.obs_dim = OBS_DIM_374
        self.num_components = num_components
        self.dense = dense
        self.action_space = "normalized" if dense and coord_mode == "relative" else coord_mode
        self.peer_entity = nn.Sequential(nn.Linear(8, 32), nn.Tanh(),
                                         nn.Linear(32, 16), nn.Tanh())
        nn.init.zeros_(self.peer_entity[2].weight)
        nn.init.zeros_(self.peer_entity[2].bias)
        if dense:
            # Preserve the original encoder and feed new context via extra GRU columns.
            self.encoder = nn.Sequential(nn.Linear(374, hidden), nn.LayerNorm(hidden),
                                         nn.Tanh(), nn.Linear(hidden, hidden),
                                         nn.LayerNorm(hidden), nn.Tanh())
            del self.semantic
            del self.actor
            self.rnn = nn.GRU(hidden + 64 + 32 + 48, hidden)
            self.privileged_dim = privileged_dim
            self.critic[0] = nn.Linear(hidden + privileged_dim, 128)
            with torch.no_grad():
                self.encoder[0].weight[:, 358:].zero_()
                self.rnn.weight_ih_l0[:, hidden:hidden + 96].zero_()
        else:
            self.coord = nn.Linear(16, 96, bias=False)
            nn.init.zeros_(self.coord.weight)
            self.rnn = nn.GRU(96 + 64 + 32 + 48, hidden)
        if critic_norm:
            # Keep affine parameters under critic.* for warmup and group clipping.
            self.critic = nn.Sequential(nn.LayerNorm(hidden + self.privileged_dim), *self.critic)
        if gate_mlp:
            self.mode_gate = nn.Sequential(nn.Linear(hidden, 64), nn.Tanh(),
                                           nn.Linear(64, num_components))
        self.mdn = MDN2DHead(hidden, num_components, min_log_std, max_log_std)
        with torch.no_grad():
            # Zero the first residual only. Other modes need distinct gradients.
            self.mdn.projection.weight.view(-1, 5, hidden)[:, 0].zero_()
            self.mdn.projection.bias.view(-1, 5)[:, 0].zero_()
            self.mdn.projection.weight[1:3].zero_()
            self.mdn.projection.bias[1:3].zero_()
            self.mdn.projection.bias[0] = 1.
            self.mdn.projection.bias.view(-1, 5)[:, 3:] = (min_log_std + max_log_std) / 2

        self.option_value = option_value
        self.learned_termination = learned_termination
        self.duration_credit = duration_credit or option_value or learned_termination
        with torch.random.fork_rng(devices=[]):
            if option_value:
                self.option_q = nn.Sequential(nn.Linear(374, 64), nn.Tanh(), nn.Linear(64, num_components))
                nn.init.zeros_(self.option_q[-1].weight)
                nn.init.zeros_(self.option_q[-1].bias)
            if learned_termination:
                self.termination = nn.Sequential(nn.Linear(374, 32), nn.Tanh(), nn.Linear(32, num_components))
                nn.init.zeros_(self.termination[-1].weight)
                nn.init.constant_(self.termination[-1].bias, -.2)
        self.twohot_critic = twohot_critic
        if twohot_critic:
            from .offline_p3 import TwoHotValue
            with torch.random.fork_rng(devices=[]):
                self.critic[-1] = TwoHotValue(self.critic[-1].in_features)
        self.peer_attention = bool(peer_attention)
        if self.peer_attention:
            # Do not shift random draws for existing transferred heads.
            with torch.random.fork_rng(devices=[]):
                self.peer_update = PeerAttention()

    def peer_relations(self, base334):
        outputs = []
        for slot in PEERS:
            ix, iy, ih = (3 * FIELD_INDEX[f"ally.{slot}.{k}"] for k in ("x", "y", "hp"))
            x = base334
            age = torch.maximum(x[..., ix + 2], x[..., iy + 2])
            hp_ok = (x[..., ih + 1] > .5) & (x[..., ih + 2] <= MAX_AGE)
            alive = hp_ok & (x[..., ih] > 0)
            valid = alive & (age <= MAX_AGE)
            for i in (ix, iy, SELF_X, SELF_Y):
                valid = valid & (x[..., i + 1] > .5)
            dx = (x[..., ix] - x[..., SELF_X]) * valid
            dy = (x[..., iy] - x[..., SELF_Y]) * valid
            dist = torch.linalg.vector_norm(torch.stack((dx, dy), -1), dim=-1)
            entity = torch.stack((dx, dy, dist, valid, x[..., ih] * hp_ok,
                                  hp_ok, alive, age), dim=-1)
            outputs.append(self.peer_entity(entity))
        peers = torch.cat(outputs, -1)
        if self.peer_attention:
            peers = self.peer_update(peers, peer_mask(base334))
        return peers

    def forward_mdn(self, obs, hidden, privileged=None, starts=None, *, return_bins=False):
        if obs.ndim != 3 or obs.size(-1) != OBS_DIM_374:
            raise ValueError("expected [T,B,374]")
        t, b, _ = obs.shape
        base = obs[..., :334]
        if self.dense:
            encoded = self.encoder(obs)
        else:
            encoded = self.encoder(obs[..., :358]) + self.semantic(self.semantic_features(base))
            encoded = encoded + self.coord(obs[..., 358:])
        grid = self.map_encoder(self.map_grid).expand(t, b, -1)
        z = torch.cat((encoded, self.relations(base), grid, self.peer_relations(base)), -1)
        h = hidden.unsqueeze(0)
        if starts is None:
            states, h = self.rnn(z, h)
        else:
            if starts.shape != (t, b):
                raise ValueError("expected starts [T,B]")
            parts = []
            for i in range(t):
                h = h.masked_fill(starts[i].bool()[None, :, None], 0.)
                step, h = self.rnn(z[i:i+1], h)
                parts.append(step)
            states = torch.cat(parts)
        logits, mu, logs = self.mdn(states)
        if self.gate_mlp:
            logits = self.mode_gate(states)
        if not self.dense:
            mu = mu + self.actor(states)[..., None, :2]
        value = bins = None
        if privileged is not None:
            inputs = torch.cat((states.detach(), privileged.detach()), -1)
            if self.twohot_critic:
                head = self.critic[-1]
                bins = head.head(self.critic[:-1](inputs))
                value = head.decode(bins)
            else:
                value = self.critic(inputs).squeeze(-1)
        outputs = logits, mu, logs, value, h[0]
        return (*outputs, bins) if return_bins else outputs

    forward = forward_mdn


def migrate_from_chase_or_mdn(source_ckpt_dict_or_path, num_components=4, grid=None,
                              polygons=None):
    """Return (model, original payload). Only load trusted legacy pickle files.

    Bare relative state dicts require the six source polygons. Bare dense states
    use the TacticalMDNPolicy default log scale limits unless supplied in payload.
    """
    payload = source_ckpt_dict_or_path
    if isinstance(payload, (str, Path)):
        payload = torch.load(payload, map_location="cpu", weights_only=False)
    state = payload.get("state_dict", payload.get("model", payload))
    hidden = state["rnn.weight_hh_l0"].size(1)
    dense = "actor.weight" not in state
    if grid is None:
        grid = state["map_grid"][0] if "map_grid" in state else payload.get("grid")
    if grid is None:
        grid = torch.zeros(3, 30, 56)
    if polygons is None:
        polygons = payload.get("polygons", [])
    if not dense and len(polygons) != 6:
        raise ValueError("relative checkpoints require six source polygons")
    single = not dense and "mdn.projection.weight" not in state
    model = AllyAwareMDNPolicy(
        grid, polygons, hidden, num_components, dense=dense,
        min_log_std=payload.get("min_log_std", -3.2 if dense else -3.),
        max_log_std=payload.get("max_log_std", -1.2 if dense else -.4),
        privileged_dim=state["critic.0.weight"].size(1) - hidden)
    dst = model.state_dict()
    plain = "encoder.0.weight" in state and not dense
    expected = set(dst)
    expected.difference_update(k for k in dst if k.startswith(("peer_entity.", "coord.")))
    if dense:
        expected.difference_update(k for k in dst if k.startswith(("entity.", "map_encoder.", "map_grid")))
    if plain:
        expected.difference_update(k for k in dst if k.startswith("encoder.tactical."))
    if single:
        # Chase uses the last two actor rows for log standard deviation.
        model.mdn.min_log_std, model.mdn.max_log_std = -2.8, .5
        for suffix in ("weight", "bias"):
            dst["mdn.projection." + suffix][3:5].copy_(state["actor." + suffix][2:4])
        expected.difference_update(k for k in dst if k.startswith("mdn."))
    for name, tensor in state.items():
        if plain and name.startswith("encoder."):
            name = name.replace("encoder.", "encoder.base.", 1)
        if name not in expected:
            raise ValueError(f"unexpected source key {name}")
        expected.remove(name)
        if name == "rnn.weight_ih_l0" or (dense and name == "encoder.0.weight"):
            width = (hidden if dense else 192) if name.startswith("rnn") else 358
            if tensor.shape != dst[name][:, :width].shape:
                raise ValueError(f"incompatible width for {name}")
            dst[name][:, :width].copy_(tensor)
        elif name.startswith("mdn.projection."):
            if len(tensor) % 5 or len(tensor) > 5 * num_components:
                raise ValueError("cannot truncate or split source MDN components")
            dst[name][:len(tensor)].copy_(tensor)
        else:
            dst[name] = tensor
    if expected:
        raise ValueError(f"missing source keys: {sorted(expected)}")
    model.load_state_dict(dst)
    return model, payload


def save_ally_mdn_ckpt(path, model, config=None, signature="", **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(**extra, option_value=model.option_value, learned_termination=model.learned_termination,
                    duration_credit=model.duration_credit, twohot_critic=model.twohot_critic, peer_attention=model.peer_attention, schema=SCHEMA, state_dict=model.state_dict(),
                    polygons=model.polygons, hidden=model.hidden, dense=model.dense,
                    coord_mode=model.coord_mode, critic_norm=model.critic_norm, gate_mlp=model.gate_mlp,
                   privileged_dim=model.privileged_dim, num_components=model.num_components,
                    min_log_std=model.mdn.min_log_std, max_log_std=model.mdn.max_log_std,
                    coord_fields=COORD_FIELDS, config=config or {}, signature=signature), tmp)
    tmp.replace(path)


def load_ally_mdn_ckpt(path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("schema") != SCHEMA or tuple(payload.get("coord_fields", ())) != COORD_FIELDS:
        raise ValueError("incompatible ally checkpoint")
    state = payload["state_dict"]
    keys = ("hidden", "num_components", "dense", "privileged_dim", "min_log_std", "max_log_std")
    model = AllyAwareMDNPolicy(state["map_grid"][0], payload["polygons"],
                               coord_mode=payload.get("coord_mode", "relative"),
                               critic_norm=payload.get("critic_norm", False),
                               gate_mlp=payload.get("gate_mlp", False),
                               option_value=payload.get("option_value", False),
                               learned_termination=payload.get("learned_termination", False),
                               duration_credit=payload.get("duration_credit", False),
                               twohot_critic=payload.get("twohot_critic", False),
                               peer_attention=payload.get("peer_attention", False),
                               **{k: payload[k] for k in keys})
    model.load_state_dict(state)
    return model.to(device).eval(), payload
