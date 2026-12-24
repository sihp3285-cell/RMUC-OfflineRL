"""Path 2 v4: Pretrained `chase/best.pt` 358-dim Backbone + Exact Step-0 Residual MDN2DHead.

At step 0 (before any PPO update), Mode 0 is bit-for-bit identical to frozen `chase/best.pt`
(`513.2 DPM`, `61.1%` Realism Suite, `35.0%` `21171000` Heldout), while Modes 1 & 2 provide
multimodal tactical branches learned purely via online Recurrent MDN-PPO.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn

from rm_rl.continuous_recovery.model import load as load_chase334
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.task import Task
from rm_rl.radar_stability.policy import StableController
from rm_rl.recovery_supervisor7.boundary import Boundary
from rm_rl.recovery_supervisor7.tasks import ReturnTask, SupplyTask
from rm_rl.tactical_diversity7.features import BASE_DIM, CANONICAL_SUPPLY, TACTICAL_FIELDS, build_obs358, extract_tactical_context
from rm_rl.tactical_diversity7.mdn_head import MDN2DHead
from rm_rl.tactical_diversity7.model import TacticalChasePolicy
from rm_rl.tactical_diversity7.supervisor import choose_segmented_retreat_waypoint
from rm_rl.waypoint.protocol27 import FIELD_INDEX

SCHEMA = "tactical_pretrained_mdn7_v1"


class PretrainedMDNPolicy(TacticalChasePolicy):
    """358-dim `chase/best.pt` backbone (CNN map + relations + semantic + GRU128) + Residual MDN2DHead(K=3)."""

    def __init__(self, grid, polygons, hidden: int = 128, num_components: int = 3, equal_pi_init: bool = False):
        super().__init__(grid, polygons, hidden)
        self.num_components = num_components
        self.equal_pi_init = bool(equal_pi_init)
        self.mdn = MDN2DHead(
            hidden,
            num_components=num_components,
            min_log_std=-3.0,
            max_log_std=-0.4,
            init_mu=((0.0, 0.0), (-0.35, 0.25), (0.45, -0.10)) if num_components == 3 else None,
        )
        # Zero-init delta_mu & log_std weights so Mode 0 == chase/best.pt at step 0.
        # When equal_pi_init=True, break symmetry on pi_logits weights (std=0.05) with equal 0.0 biases
        # so all 3 modes immediately specialize under deterministic argmax!
        with torch.no_grad():
            self.mdn.projection.weight.zero_()
            bias = self.mdn.projection.bias.view(num_components, 5)
            bias[:, 0].zero_()
            if equal_pi_init:
                w = self.mdn.projection.weight.view(num_components, 5, hidden)
                nn.init.normal_(w[:, 0, :], mean=0.0, std=0.05)
            else:
                bias[0, 0] = 0.8  # Mode 0 starts as primary 513-DPM anchor
            bias[:, 3:].fill_(-1.4)  # moderate initial exploration std

    def forward_mdn(self, obs: torch.Tensor, hidden: torch.Tensor, privileged=None, starts=None):
        """Time-first [T, B, 358] -> (pi_logits, mu, log_std, value, next_h) in native `decode` action space."""
        t, b, _ = obs.shape
        base334 = obs[..., :BASE_DIM]
        encoded = self.encoder(obs) + self.semantic(self.semantic_features(base334))
        z = torch.cat([encoded, self.relations(base334), self.map_encoder(self.map_grid).expand(t, b, -1)], -1)
        if starts is None or not starts.any():
            states, h = self.rnn(z, hidden[None])
        else:
            parts = []
            h = hidden[None]
            for i in range(t):
                h = h * (1.0 - starts[i].float())[None, :, None]
                part, h = self.rnn(z[i : i + 1], h)
                parts.append(part)
            states = torch.cat(parts)

        base_raw = self.actor(states)  # [T, B, 4]
        base_mu = base_raw[..., :2].unsqueeze(-2)  # [T, B, 1, 2]
        pi_logits, delta_mu, log_std = self.mdn(states)
        # Residual multimodal means anchored around pretrained chase/best.pt action!
        mu = base_mu + delta_mu
        value = None if privileged is None else self.critic(torch.cat([states.detach(), privileged], -1)).squeeze(-1)
        return pi_logits, mu, log_std, value, h[0]


def migrate_chase334_to_mdn(
    source_ckpt: str | Path,
    num_components: int = 3,
    *,
    equal_pi_init: bool = False,
) -> tuple[PretrainedMDNPolicy, dict]:
    old, state = load_chase334(source_ckpt)
    model = PretrainedMDNPolicy(
        old.map_grid[0].numpy(),
        old.polygons,
        old.hidden,
        num_components=num_components,
        equal_pi_init=equal_pi_init,
    )
    remapped = {
        ("encoder.base." + k[len("encoder.") :] if k.startswith("encoder.") else k): v
        for k, v in old.state_dict().items()
    }
    res = model.load_state_dict(remapped, strict=False)
    assert all(k.startswith(("encoder.tactical.", "mdn.")) for k in res.missing_keys) and not res.unexpected_keys
    return model, state


def save_pretrained_mdn_ckpt(path: str | Path, model: PretrainedMDNPolicy, config: dict, signature: str, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "tactical_fields": list(TACTICAL_FIELDS),
            "hidden": model.hidden,
            "num_components": model.num_components,
            "grid": model.map_grid[0].detach().cpu().numpy(),
            "polygons": model.polygons,
            "state_dict": model.state_dict(),
            "signature": signature,
            "config_keys": sorted(config.keys()),
            **extra,
        },
        tmp,
    )
    tmp.replace(path)


def load_pretrained_mdn_ckpt(path: str | Path, device: str = "cpu") -> tuple[PretrainedMDNPolicy, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported schema: {payload.get('schema')}")
    model = PretrainedMDNPolicy(
        payload["grid"],
        payload["polygons"],
        hidden=int(payload["hidden"]),
        num_components=int(payload["num_components"]),
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload


class PretrainedMDNController(StableController):
    """Deploys PretrainedMDNPolicy with exact native `decode(action, obs334)` + roof-safe bypass."""

    def __init__(
        self,
        config: dict,
        mdn_ckpt: str,
        return_enabled: bool = True,
        route_enabled: bool = False,
        segmented_retreat: bool = True,
    ):
        super().__init__(config, return_enabled=return_enabled, route_enabled=route_enabled)
        self.mdn_model, _ = load_pretrained_mdn_ckpt(mdn_ckpt, device="cpu")
        self.mdn_h = torch.zeros(1, self.mdn_model.hidden)
        self.segmented_retreat = bool(segmented_retreat)
        self.comp_tick_counts = Counter()
        self.segmented_retreat_ticks = 0
        self.roof_routed_ticks = 0

    def _base_predict(self, env, row, defense_goal=None):
        obs334 = row["obs"][:334]
        now = float(env.frame["time"])
        recovering = self.demand.update(obs334, now)
        if not row["decision_active"]:
            self.mdn_h.zero_()
            self.h["recovery"].zero_()
            self.previous_mode = None
            self.bridge = None
            self.action_source = "inactive"
            return np.zeros(2, np.float32)

        tctx = extract_tactical_context(obs334)
        danger = tctx["enemy_ctrl"]

        if recovering:
            if self.bridge is not None:
                self.events.append({"time": now, "kind": "return_interrupted_by_resource_need"})
                self.bridge = None
            desired = "recovery"
        else:
            if self.demand.completed and self.return_enabled and danger:
                self.bridge = ReturnTask(env.planner, now, obs334)
                self.events.append({"time": now, "kind": "return_started"})
            if self.bridge is not None:
                self.bridge.update(obs334, now)
                if self.bridge.phase in ("failed", "complete"):
                    self.events.append({"time": now, "kind": "return_" + self.bridge.phase, "reason": self.bridge.failure})
                    self.bridge = None
            desired = "return" if self.bridge is not None else "chase"

        entry = desired != self.previous_mode or row["rnn_reset"]
        if desired != self.mode:
            self.mode = desired
            self.switches += 1
            self.since = now
        if entry:
            if desired == "chase":
                self.mdn_h.zero_()
            elif desired == "recovery":
                self.h["recovery"].zero_()
            self.task = (
                SupplyTask(env.planner, now, self.demand)
                if desired == "recovery"
                else self.bridge
                if desired == "return"
                else Task("chase", env.planner, now, 1e9, ())
            )
        self.previous_mode = desired
        self.task.update(obs334, now)

        if not isinstance(env.command, Boundary):
            previous = env.command
            env.command = Boundary(self.c, self.task, self.route_enabled)
            for name in ("filter", "raw", "rejected", "previous_xy", "previous_t"):
                setattr(env.command, name, getattr(previous, name))
        env.command.task = self.task

        origin = localization(obs334)
        if desired == "return":
            driver = "return_goal_rule"
            goal = self.task.goal
        elif desired == "recovery" and self.demand.ready:
            driver = "confirm_completion_hold"
            goal = self.task.goal
        elif desired == "recovery" and self.demand.ammunition_only:
            driver = "ammo_supply_rule"
            if self.segmented_retreat and origin is not None and self.task.goal is not None and math.dist(origin, self.task.goal) > 4.5:
                wp = choose_segmented_retreat_waypoint(env.planner, origin, self.task.goal, tctx["enemies"])
                goal = wp if wp is not None else self.task.goal
                self.segmented_retreat_ticks += 1
            else:
                goal = self.task.goal
        elif desired == "recovery":
            supply_target = self.task.goal if self.task.goal is not None else np.asarray(CANONICAL_SUPPLY, np.float32)
            if self.segmented_retreat and origin is not None and math.dist(origin, supply_target) > 4.5:
                driver = "segmented_far_retreat"
                wp = choose_segmented_retreat_waypoint(env.planner, origin, supply_target, tctx["enemies"])
                goal = wp if wp is not None else supply_target
                self.segmented_retreat_ticks += 1
            else:
                driver = "recovery_network"
                if driver != self.previous_driver:
                    self.h["recovery"].zero_()
                inp = np.concatenate([obs334, self.task.vector()]).astype(np.float32)
                with torch.no_grad():
                    dist, _, self.h["recovery"] = self.models["recovery"](torch.from_numpy(inp)[None, None], self.h["recovery"])
                goal = decode(dist.mean[0, 0].numpy(), inp)
        else:
            driver = "chase_network"
            obs358 = build_obs358(obs334)
            with torch.no_grad():
                x = torch.as_tensor(obs358, dtype=torch.float32)[None, None]
                starts = torch.tensor([[float(row["rnn_reset"])]])
                pi_l, mu, lstd, _, self.mdn_h = self.mdn_model.forward_mdn(x, self.mdn_h, starts=starts)
                action, _, comp_t = self.mdn_model.mdn.sample(pi_l, mu, lstd, deterministic=True)
                comp_idx = int(comp_t[0, 0].item())
                raw_goal = decode(action[0, 0].numpy(), obs334)
            self.comp_tick_counts[f"mode_{comp_idx}"] += 1

            # Keep Mode 0 pure chase/best.pt; apply roof-safe bypass for multimodal offsets (Modes 1 & 2)
            if comp_idx != 0 and origin is not None and math.dist(origin, raw_goal) > 3.0 and not env.planner.segment(origin, raw_goal):
                safe_dest = raw_goal
                if not env.planner.safe.valid(safe_dest):
                    idx = env.planner.nearest(safe_dest)
                    if idx is None:
                        idx = int(np.argmin(((env.planner.points - np.asarray(safe_dest, dtype=np.float64)) ** 2).sum(1)))
                    safe_dest = env.planner.points[idx]
                wp = env.planner.waypoint(origin, safe_dest, lookahead=4.2)
                if wp is not None:
                    goal = wp
                    self.roof_routed_ticks += 1
                else:
                    goal = raw_goal
            else:
                goal = raw_goal

        self.previous_driver = driver
        self.action_source = driver
        if goal is None:
            return np.zeros(2, np.float32) if origin is None else np.asarray(origin, np.float32)
        return np.asarray(goal, np.float32)

    def predict(self, env, row, defense_goal=None):
        obs = row["obs"]
        now = float(env.frame["time"])
        command = env.command
        previous = command.filter.current
        if any(command.last.get(k) for k in ("route_unavailable", "unresolved", "task_failed")):
            previous = None

        self.link_mode = self.link.update(obs, now, row["decision_active"])
        if self.link_mode == "stop":
            self._base_predict(env, {**row, "decision_active": False}, defense_goal)
            self.previous_driver = None
            self.last_trusted_chase_s = None
            self.output_mode = "no_coordinate"
            self.progress.suspend()
            return None

        goal = self._base_predict(env, row, defense_goal)
        chase = self.action_source == "chase_network"
        if self.link_mode != "normal":
            self.progress.suspend()
            if not chase and self.task and self.task.goal is not None and self.task.phase != "failed":
                self.last_trusted_chase_s = None
                self.output_mode = "confirmed_task"
                return self._replace_goal(env, self.task.goal)
            self.previous_driver = None
            current = env.command.filter.current
            rejected = any(env.command.last.get(flag) for flag in ("route_unavailable", "unresolved", "task_failed"))
            if (
                chase
                and current is not None
                and not rejected
                and self.last_trusted_chase_s is not None
                and now - self.last_trusted_chase_s <= 1.0 + 1e-6
            ):
                self.output_mode = "bridge_one_tick"
                return current.copy()
            self.last_trusted_chase_s = None
            origin = localization(obs)
            if origin is not None and env.planner.safe.valid(origin):
                self.output_mode = "hold_position"
                return self._replace_goal(env, origin)
            self.output_mode = "no_coordinate"
            return None

        self.last_trusted_chase_s = now if chase else None
        self.output_mode = "original"
        if goal is None or not chase:
            self.progress.suspend()
            return goal

        age = float(obs[3 * FIELD_INDEX["ally.7.x"] + 2]) * 5.0
        if age > 1.25:
            self.progress.suspend()
            return goal
        origin = localization(obs)
        replacement = self.progress.update(origin, now - age, now, previous, goal, env.planner)
        if replacement is None:
            return goal
        self.last_trusted_chase_s = None
        self.previous_driver = None
        if self.progress.state == "hold_after_exhaustion":
            self.output_mode = "released_after_exhaustion"
            return None
        self.output_mode = self.progress.state
        if not env.planner.safe.valid(replacement) or not env.planner.segment(origin, replacement, True):
            return None
        return self._replace_goal(env, np.asarray(replacement, np.float32))

    def audit(self) -> dict:
        base = super().audit() if hasattr(super(), "audit") else {}
        return {
            **base,
            "comp_tick_counts": dict(self.comp_tick_counts),
            "segmented_retreat_ticks": int(self.segmented_retreat_ticks),
            "roof_routed_ticks": int(self.roof_routed_ticks),
        }
