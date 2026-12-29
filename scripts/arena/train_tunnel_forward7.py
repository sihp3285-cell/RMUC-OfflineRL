"""GPU Online Recurrent Ally-Aware MDN-PPO Trainer for Team Tunnel-Capable Folding Omni Sentry (`2773 S27-T`).

v3 Multi-Route Architecture (integrating Task E1-E3 + Task F1-F3):
  - Isolated `arena-tunnel-sentry-1.0.0` (`2773 S27-T`: omni 4.0 m/s chassis + 0.8s folding turret for 250mm tunnels)
  - Asymmetric Realistic Weapon Ranges (Sentry 7m / Infantry 10m / Hero 42mm 14m) + 25% Sim2Real perturbations
  - 26-Opponent League (`pool_2773_v2.json`: all 24 League v2 opponents + `tunnel_camper_ambush` & `tunnel_split_blocker`)
  - F1 `ppo_core.py`: Exact `-MI` optimization (`bal_coef == cond_ent_penalty`, `cat_ent_coef=0`), `mode_loss_scale`,
    independent Actor/Critic gradient clipping, RunningReturnNormalizer, Huber+Clipped value loss, pre-step KL reject
  - F2/F3 `model.py` + `controller.py`: `coord_mode="absolute"` (inverse-tanh anchored modes eliminating x=0/28 wall-lock!),
    `critic_norm=True` (`LayerNorm`), and independent 2-layer `mode_gate` MLP (`gate_mlp=True`)
  - E3 `project_multi_route_goal(..., keep_central_deck=True)` + `TunnelPlanner.waypoint` ramp climbing onto Central Highland Deck
  - Positive-baseline v3 combat-first reward (forward killzone + Central Highland Deck + tunnel 1.5x cooling + clean survival).
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
from statistics import fmean
import time
import traceback
from typing import Any

import numpy as np
import torch

from rm_rl.ally_coord7.features import SpatialTelemetryTracker, extract_coord_context
from rm_rl.ally_coord7.model import (
    AllyAwareMDNPolicy,
    decode_action,
    save_ally_mdn_ckpt,
)
from rm_rl.ally_coord7.transfer import TransferSpec, build_transferred_policy, provenance
from rm_rl.ally_coord7.schedule import AdaptivePPOScheduler
from rm_rl.ally_coord7.ppo_core import (
    PPOConfig,
    RunningReturnNormalizer,
    hierarchical_log_prob,
    ppo_update_step,
)
from rm_rl.ally_coord7.shaping import CoordShapingConfig, compute_coordination_shaping
from rm_rl.continuous.env import sentry
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.train import advantages
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.league_v2.pool import load_pool_v2, resolve_strategy_path
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.tactical_diversity7.features import CANONICAL_OWN_CENTRAL, extract_tactical_context
from rm_rl.tunnel_sentry7.corridor import project_deck_goal
from rm_rl.tunnel_sentry7.env import TunnelAsymmetricArena, project_tunnel_safe_goal
from rm_rl.tunnel_sentry7.runtime import TUNNEL_RUNTIME
from rm_rl.tunnel_sentry7.tunnel_planner import TunnelPlanner
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint.research_run import CheckedRunner
from scripts.arena.probe_sim_fidelity_asymmetric import ROLE_RANGE_M, install_asymmetric_weapon_gate


DEFAULT_POOL_2773 = ROOT / "configs/league/pool_2773_v2.json"

SHAPING_CFG = CoordShapingConfig(
    w_sync_advance=0.80,
    w_isolated_loss=0.70,
    w_dwell_decay=0.015,
    w_cross_angle=0.35,
    grace_s=6.0,
    progress_m=0.5,
)


def load_training_pool(pool_path: Path | None) -> tuple[dict[str, Any], Path]:
    if pool_path is not None:
        p = pool_path.resolve()
        return json.loads(p.read_text(encoding="utf-8")), p
    if DEFAULT_POOL_2773.exists():
        return json.loads(DEFAULT_POOL_2773.read_text(encoding="utf-8")), DEFAULT_POOL_2773
    p = ROOT / "configs/league/pool_v2.json"
    return load_pool_v2(), p


def sample_tunnel_episode(rng: random.Random, pool: dict[str, Any]) -> tuple[str, str, str, str, str, bool]:
    tier_weights = pool["opponent_sampling_weights"]
    tiers = list(tier_weights.keys())
    weights = [float(tier_weights[t]) for t in tiers]
    chosen_tier = rng.choices(tiers, weights=weights, k=1)[0]
    opp = rng.choice([o for o in pool["opponents"] if o["tier"] == chosen_tier])
    ally = rng.choice(pool["teammates"])

    u = rng.random()
    if u < 0.16:
        link_prof, ch_pert = "wireless_delay", True
    elif u < 0.25:
        link_prof, ch_pert = "referee_degraded", True
    else:
        link_prof, ch_pert = "reference", False
    return (
        opp["id"],
        resolve_strategy_path(opp["source_path"]),
        ally["id"],
        resolve_strategy_path(ally["source_path"]),
        link_prof,
        ch_pert,
    )


def compute_tunnel_v3_reward(
    before_frame: dict[str, Any],
    after_frame: dict[str, Any],
    side: str,
    prev_ctx: dict[str, Any],
    curr_ctx: dict[str, Any],
    curr_obs334: np.ndarray,
    prev_goal: np.ndarray | None,
    goal: np.ndarray,
    done: bool,
) -> tuple[float, dict[str, float]]:
    """v3 Positive-Baseline Multi-Route reward for `2773 S27-T` (Combat + Central Deck + Tunnels + Survival)."""
    other = "blue" if side == "red" else "red"
    r_prev = sentry(before_frame, side)
    r_curr = sentry(after_frame, side)

    px, py = canonical_xy(r_curr["x"], r_curr["y"], side)
    dmg_delta = max(0.0, float(r_curr["damage"]) - float(r_prev["damage"]))
    hp_loss = max(0.0, float(r_prev["hp"]) - float(r_curr["hp"]))
    died = bool(r_prev["alive"] and not r_curr["alive"])
    alive = bool(r_curr.get("alive", True))
    hp_frac = float(r_curr.get("hp", 400.0)) / max(float(r_curr.get("max_hp", 400.0)), 1.0)
    ammo_now = float(r_curr.get("ammo", 100.0))
    cool_mult = float(r_curr.get("cooling_multiplier", 1.0))

    own_outpost = after_frame.get("positions", {}).get(f"{side}_outpost", {})
    foe_outpost = after_frame.get("positions", {}).get(f"{other}_outpost", {})
    foe_base_hp = float(after_frame.get("bases", {}).get(other, {}).get("hp", 5000.0))
    own_ctrl = own_outpost.get("controller") == side
    own_lost = own_outpost.get("controller") == other
    foe_disrupted = foe_outpost.get("controller") != other
    dist_central = math.hypot(px - CANONICAL_OWN_CENTRAL[0], py - CANONICAL_OWN_CENTRAL[1])

    # 1. Positive-baseline combat reward (rewards winning gunfights in midfield & enemy half!)
    if 13.5 <= px <= 22.0:
        fwd_dmg_mult = 1.70
    elif 11.5 <= px < 13.5:
        fwd_dmg_mult = 1.30
    elif px > 22.0:
        fwd_dmg_mult = 1.15
    else:
        fwd_dmg_mult = 1.0
    if own_lost and dist_central > 5.0 and px < 13.0:
        fwd_dmg_mult *= 0.70
    delta_out = (dmg_delta / 70.0) * fwd_dmg_mult
    delta_hp = hp_loss / 115.0
    r_combat = delta_out - delta_hp - (2.20 if died else 0.0)
    r_outpost = (0.065 if own_ctrl else (-0.040 if own_lost else 0.0)) + (0.095 if foe_disrupted else 0.0)

    # 2. Pure-protocol ally-coordination & crossfire shaping
    c_shaping = dict(curr_ctx)
    c_shaping["local_dwell_s"] = min(float(curr_ctx["local_dwell_s"]), SHAPING_CFG.grace_s + 14.0)
    r_coord, parts = compute_coordination_shaping(prev_ctx, c_shaping, dmg_delta / 75.0, hp_loss / 115.0, SHAPING_CFG)

    # 3. Multi-route territory pressure: Upper/Lower Tunnels + Central Highland Deck + Anti-Hide
    r_forward = 0.0
    r_deck = 0.0
    r_tunnel = 0.0
    r_camp = 0.0
    tctx = extract_tactical_context(curr_obs334)
    n_close_7m = sum(1 for e in tctx["enemies"] if e[0] <= 7.2)
    force_bal = float(curr_ctx.get("local_force_balance", 0.0))
    peer_alive = float(curr_ctx.get("peer_alive_frac", 0.0))
    cross_ang = float(curr_ctx.get("peer_crossfire_angle", 0.0))

    in_central_deck = False
    over_deep = False
    if alive and curr_ctx.get("pos_valid", False):
        cx = float(curr_ctx["x"])
        cy = float(curr_ctx["y"])
        in_central_deck = (10.8 <= cx <= 17.6) and (3.0 <= cy <= 12.0)
        in_tunnel_band = (10.0 <= cx <= 18.8) and (cy <= 2.8 or cy >= 12.2)
        over_deep = cx > 23.2

        if hp_frac >= 0.40 and ammo_now >= 20.0:
            burst_damp = 0.35 if (hp_loss >= 45.0 and dmg_delta == 0.0) else 1.0
            if 13.8 <= cx <= 21.8:
                r_forward += 0.090 * burst_damp
            elif 12.2 <= cx < 13.8:
                r_forward += 0.040 * burst_damp
            if in_central_deck and cx >= 11.0:
                r_deck += 0.060 * burst_damp
                if n_close_7m >= 1 or peer_alive >= 0.30:
                    r_deck += 0.030 * burst_damp
            if 13.5 <= cx <= 21.8 and peer_alive >= 0.30 and force_bal >= -0.25:
                r_forward += 0.035 + 0.025 * cross_ang
            # Reward real RMUC 2027 tunnel_through 1.5x cooling buff while contesting forward!
            if cool_mult >= 1.45 and 12.0 <= cx <= 22.0:
                r_tunnel += 0.055 * burst_damp

        if prev_ctx.get("pos_valid", False):
            prev_x = float(prev_ctx["x"])
            dx_raw = cx - prev_x
            if hp_frac >= 0.48 and not own_lost:
                dx_pot = min(cx, 19.5) - min(prev_x, 19.5)
                r_forward += 0.055 * max(-0.8, min(0.8, dx_pot))
            elif cx >= 14.0 and hp_frac < 0.45:
                # Reward clean survival disengagement back toward midfield cover / supply
                if dx_raw < -0.04:
                    r_forward += 0.060 * min(0.8, -dx_raw)

        # Gentle boundary discouraging blind spawn-wall diving past x=23.2m
        if over_deep and not (foe_disrupted and foe_base_hp < 1500.0):
            r_forward -= 0.065

        # Tunnel-mouth ambush breakout nudge
        if in_tunnel_band and n_close_7m >= 2 and hp_loss > dmg_delta + 15.0:
            r_tunnel -= 0.045

        # Strong anti-pocket & anti-spawn-hiding penalty!
        if bool(curr_ctx.get("in_lower_right_pocket")) and float(curr_ctx.get("local_dwell_s", 0.0)) >= 5.0:
            r_camp -= 0.060
        elif cx < 9.5 and hp_frac >= 0.65 and ammo_now >= 60.0 and n_close_7m == 0:
            r_camp -= 0.060
        elif cx < 11.5 and hp_frac >= 0.65 and ammo_now >= 60.0 and n_close_7m == 0 and not own_lost:
            r_camp -= 0.025

    r_stuck = 0.0
    if alive and curr_ctx.get("pos_valid", False) and prev_ctx.get("pos_valid", False):
        step_disp = math.hypot(float(curr_ctx["x"]) - float(prev_ctx["x"]), float(curr_ctx["y"]) - float(prev_ctx["y"]))
        dist_to_goal = float(math.hypot(float(goal[0]) - float(curr_ctx["x"]), float(goal[1]) - float(curr_ctx["y"])))
        folding = 0.02 < float(r_curr.get("transform_progress", 0.0)) < 0.98
        if dist_to_goal > 1.8 and step_disp < 0.10 and n_close_7m == 0 and not folding:
            r_stuck = -0.055

    r_smooth = 0.0
    if prev_goal is not None:
        jump = float(math.dist(prev_goal, goal))
        if jump > 8.5:
            r_smooth = -0.008 * min(jump - 8.5, 6.0)

    r_term = 0.0
    if done:
        winner = after_frame.get("winner")
        if winner == side:
            r_term = 5.0
        elif winner == other:
            r_term = -2.5

    total = float(r_combat + r_outpost + r_coord + r_forward + r_deck + r_tunnel + r_camp + r_stuck + r_smooth + r_term)
    parts.update(
        r_combat=r_combat,
        r_outpost=r_outpost,
        r_forward=r_forward,
        r_deck=r_deck,
        r_tunnel=r_tunnel,
        r_camp=r_camp,
        r_stuck=r_stuck,
        r_term=r_term,
        folded=float(float(r_curr.get("transform_progress", 0.0)) >= 0.95),
        cool_buff=float(cool_mult >= 1.45),
        in_deck=float(in_central_deck),
        over_deep=float(over_deep),
    )
    return total, parts


class TunnelForwardLeagueEnv(TunnelAsymmetricArena):
    """Fast-path Multi-Route League training env on `2773 S27-T` + Asymmetric 7m/10m/14m ranges."""

    def __init__(
        self,
        base_cfg: dict[str, Any],
        pool: dict[str, Any],
        seed_offset: int = 0,
        keep_central_deck: bool = True,
        coord_mode: str = "absolute",
    ):
        slim_cfg = dict(base_cfg, opponents={})
        super().__init__(slim_cfg, chassis_perturb=False, ally_path=None, asymmetric_range=True)
        self.scoped = base_cfg.get("projection_mode", "waypoint") == "scoped"
        self.pool = pool
        self.keep_central_deck = bool(keep_central_deck)
        self.coord_mode = str(coord_mode)
        self.league_rng = random.Random(base_cfg.get("train_seed", DEFAULT_TRAIN_SEED) + seed_offset * 7919)
        self.tracker = SpatialTelemetryTracker()
        self.prev_goal: np.ndarray | None = None
        self.last_obs334: np.ndarray | None = None
        self.last_ctx: dict[str, Any] | None = None
        self._active_opp_id = ""
        self._active_opp_path = ""
        self._active_ally_id = ""
        self._active_ally_path = ""

    def fresh_strategies(self):
        self.c["opponents"] = {self._active_opp_id: self._active_opp_path} if self._active_opp_id else {}
        self.ally_path = self._active_ally_path or None
        super().fresh_strategies()
        sdk = str(Path(self.c["app"]) / "rmuc_arena")
        for p in (self._active_opp_path, self._active_ally_path):
            if p and p not in self.runners:
                runner = CheckedRunner(p, sdk)
                install_asymmetric_weapon_gate(runner.module, ROLE_RANGE_M)
                self.runners[p] = runner

    def reset_league(self, seed: int, side: str, horizon: int = 360) -> dict[str, Any]:
        opp_id, opp_path, ally_id, ally_path, link_prof, ch_pert = sample_tunnel_episode(self.league_rng, self.pool)
        self._active_opp_id, self._active_opp_path = opp_id, opp_path
        self._active_ally_id, self._active_ally_path = ally_id, ally_path
        self.chassis_perturb = ch_pert

        row = super().reset(seed, side, "full", family="full", opponent=opp_id, teammate=ally_path, horizon=horizon)
        if link_prof != "reference":
            s_cfg = dict(self.c["sensor"], position_noise_m=0.25)
            self.sensor = LinkAdapter(RadarConfig(**s_cfg), side, seed + 193, links=scenario(link_prof))
            self.features = self.sensor.observe(self.frame)

        self.planner = TunnelPlanner(self.guard, side, body=2773)
        self.execution_counts = Counter()
        self.prev_goal = None
        self.tracker.reset()
        self.last_obs334 = row["obs"][:334].copy()
        now = float(self.frame["time"])
        self.last_ctx = extract_coord_context(self.last_obs334, tracker=self.tracker, now=now)
        obs374 = np.concatenate((self.last_obs334, self.last_ctx["tactical_vector"], self.last_ctx["vector"])).astype(np.float32)
        return {
            "obs": obs374,
            "privileged": row["privileged"],
            "rnn_reset": True,
            "action_active": 1.0 if row["decision_active"] else 0.0,
            "x": float(self.last_ctx["x"]),
            "y": float(self.last_ctx["y"]),
            "in_pocket": bool(self.last_ctx["in_lower_right_pocket"]),
            "folded": 0.0,
            "cool_buff": 0.0,
            "in_deck": 0.0,
            "over_deep": 0.0,
        }

    def step_action(self, action_2d: np.ndarray) -> dict[str, Any]:
        before_frame = self.frame
        prev_ctx = self.last_ctx
        origin = localization(self.last_obs334)
        # Task F3: synchronized decode_action matching AllyCoordMDNController!
        raw_goal = decode_action(np.asarray(action_2d, dtype=np.float32), self.last_obs334, coord_mode=self.coord_mode)
        if self.keep_central_deck:
            goal = project_deck_goal(origin, raw_goal, self.planner, scoped=self.scoped)
        else:
            goal = project_tunnel_safe_goal(origin, raw_goal, self.planner)

        row = super().step(goal, trace=False)
        next_obs334 = row["obs"][:334].copy()
        now = float(self.frame["time"])
        curr_ctx = extract_coord_context(next_obs334, tracker=self.tracker, now=now)
        obs374 = np.concatenate((next_obs334, curr_ctx["tactical_vector"], curr_ctx["vector"])).astype(np.float32)

        rew, parts = compute_tunnel_v3_reward(
            before_frame, self.frame, self.side, prev_ctx, curr_ctx, next_obs334, self.prev_goal, goal, bool(row["done"])
        )
        self.prev_goal = goal.copy()
        self.last_obs334 = next_obs334
        self.last_ctx = curr_ctx
        return {
            "obs": obs374,
            "privileged": row["privileged"],
            "rnn_reset": bool(row["rnn_reset"]),
            "reward": rew,
            "done": bool(row["done"]),
            "truncated": bool(row.get("truncated", False)),
            "action_active": float(row["action_active"]),
            "x": float(curr_ctx["x"]),
            "y": float(curr_ctx["y"]),
            "in_pocket": bool(curr_ctx["in_lower_right_pocket"]),
            "stuck": bool(parts["r_stuck"] < 0.0),
            "folded": float(parts["folded"]),
            "cool_buff": float(parts["cool_buff"]),
            "in_deck": float(parts["in_deck"]),
            "over_deep": float(parts["over_deep"]),
        }


DEFAULT_TRAIN_SEED = 20261224


def ramp_penalty(coef, completed_updates, ramp_updates):
    return coef if not ramp_updates else coef * min(1., completed_updates / ramp_updates)


def episode_seed(base_cfg, serial):
    """Keep the historical progression. Other seeds use a different residue mod 239."""
    train_seed = base_cfg.get("train_seed", DEFAULT_TRAIN_SEED)
    offset = 0
    if train_seed != DEFAULT_TRAIN_SEED:
        # Bounded positive block offset, independent of worker count.
        offset = 239 * (1 + train_seed % 4000000) + 1 + train_seed % 238
    return int(base_cfg["train_seed_start"]) + 2800000 + offset + 239 * serial


def _attach_reset(transition, initial):
    """Only next policy inputs come from the new episode; preserve terminal telemetry."""
    result = transition.copy()
    for key in ("obs", "privileged", "rnn_reset"):
        result["terminal_reset" if key == "rnn_reset" else "terminal_" + key] = transition[key]
        result[key] = initial[key]
    return result


def _worker(
    pipe,
    base_cfg: dict[str, Any],
    pool: dict[str, Any],
    worker_idx: int,
    horizon_s: int,
    num_workers: int,
    keep_central_deck: bool,
    coord_mode: str,
):
    torch.set_num_threads(1)
    env = None
    count = 0

    def reset_ep():
        nonlocal count
        serial = count * num_workers + worker_idx
        count += 1
        side = ("red", "blue")[(count + worker_idx) % 2]
        seed = episode_seed(base_cfg, serial)
        return env.reset_league(seed=seed, side=side, horizon=horizon_s)

    try:
        env = TunnelForwardLeagueEnv(
            base_cfg,
            pool,
            seed_offset=worker_idx + 1,
            keep_central_deck=keep_central_deck,
            coord_mode=coord_mode,
        )
        pipe.send({"ok": True, "value": reset_ep()})
        while True:
            op, payload = pipe.recv()
            if op == "close":
                break
            row = env.step_action(payload)
            if row["done"]:
                row = _attach_reset(row, reset_ep())
            pipe.send({"ok": True, "value": row})
    except EOFError:
        pass
    except BaseException:
        try:
            pipe.send({"ok": False, "error": traceback.format_exc()})
        except (OSError, EOFError):
            pass
    finally:
        if env is not None:
            env.close()
        pipe.close()


class ParallelTunnelPool:
    def __init__(
        self,
        base_cfg: dict[str, Any],
        pool: dict[str, Any],
        num_workers: int,
        horizon_s: int,
        keep_central_deck: bool = True,
        coord_mode: str = "absolute",
    ):
        ctx = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        for i in range(num_workers):
            a, b = ctx.Pipe()
            p = ctx.Process(
                target=_worker,
                args=(b, base_cfg, pool, i, horizon_s, num_workers, keep_central_deck, coord_mode),
                daemon=True,
            )
            p.start()
            b.close()
            self.pipes.append(a)
            self.processes.append(p)
        self.initial = self.receive()

    def receive(self):
        rows = []
        for p in self.pipes:
            if not p.poll(300):
                raise TimeoutError("TunnelForwardLeagueEnv worker timeout")
            r = p.recv()
            if not r["ok"]:
                raise RuntimeError(r["error"])
            rows.append(r["value"])
        return rows

    def step(self, actions):
        for p, a in zip(self.pipes, actions):
            p.send(("step", a))
        return self.receive()

    def close(self):
        for p in self.pipes:
            try:
                p.send(("close", None))
            except (OSError, EOFError):
                pass
        for p in self.processes:
            p.join(3)
            if p.is_alive():
                p.terminate()
                p.join(3)
        for p in self.pipes:
            p.close()


def build_v3_multiroute_model(
    src_ckpt: Path,
    *,
    coord_mode: str = "absolute",
    critic_norm: bool = True,
    gate_mlp: bool = True,
    num_components: int = 4,
    init_seed: int = 0,
    reset_coord: bool = True,
    peer_attention: bool = False,
    twohot_critic: bool = False,
    duration_credit=False, option_value=False, learned_termination=False,
) -> AllyAwareMDNPolicy:
    """Compatibility wrapper for callers expecting a single model."""
    spec = TransferSpec(coord_mode=coord_mode, critic_norm=critic_norm, gate_mlp=gate_mlp,
                        num_components=num_components, reset_coord=reset_coord, peer_attention=peer_attention,
                        twohot_critic=twohot_critic, duration_credit=duration_credit,
                        option_value=option_value, learned_termination=learned_termination)
    model, report = build_transferred_policy(src_ckpt, spec, init_seed)
    model.transfer_report = report
    return model


@torch.no_grad()
def compute_mdn_and_critic_diagnostics(
    model,
    obs_t: torch.Tensor,
    h0_t: torch.Tensor,
    start_t: torch.Tensor,
    mask_t: torch.Tensor,
    mdec_t: torch.Tensor,
    roll_np: dict[str, np.ndarray],
    returns: np.ndarray,
) -> dict[str, Any]:
    """Fixed-policy evaluation of MDN specialization (MI, h_cond, h_marg, mu_sep, switch_rate) & critic EV."""
    pi_eval, mu_eval, _, _, _ = model.forward_mdn(obs_t, h0_t, None, start_t)
    act_bool = mask_t > 0.5
    ren_bool = act_bool & (mdec_t > 0.5)
    v_pi = pi_eval[act_bool]
    if v_pi.numel() > 0:
        w_det = v_pi.argmax(-1)
        det_comp = [round(float((w_det == k).float().mean().item()), 3) for k in range(model.num_components)]
    else:
        det_comp = [0.0] * model.num_components

    r_pi_logits = pi_eval[ren_bool]
    r_mu = mu_eval[ren_bool]
    if r_pi_logits.numel() > 0:
        probs = r_pi_logits.float().softmax(-1)
        h_cond = float(-(probs * probs.clamp_min(1e-8).log()).sum(-1).mean().item())
        mean_p = probs.mean(0)
        h_marg = float(-(mean_p * mean_p.clamp_min(1e-8).log()).sum().item())
        mode_mi = max(0.0, h_marg - h_cond)
        diff = r_mu[:, :, None, :] - r_mu[:, None, :, :]
        dists = torch.linalg.norm(diff.float(), dim=-1)
        k_n = r_mu.size(1)
        tri = torch.triu_indices(k_n, k_n, offset=1, device=dists.device)
        mu_sep = float(dists[:, tri[0], tri[1]].mean().item()) if tri.numel() > 0 else 0.0
    else:
        h_cond, h_marg, mode_mi, mu_sep = 0.0, 0.0, 0.0, 0.0

    comp_np = roll_np["comp"]
    mdec_np = roll_np["mode_dec"] > 0.5
    act_np = roll_np["active"] > 0.5
    start_np = roll_np["start"] > 0.5
    if comp_np.shape[0] > 1:
        sw_mask = act_np[1:] & mdec_np[1:] & (~start_np[1:])
        switch_rate = float(np.mean(comp_np[1:][sw_mask] != comp_np[:-1][sw_mask])) if sw_mask.any() else 0.0
    else:
        switch_rate = 0.0

    if act_np.sum() > 2:
        y_true = returns[act_np].astype(np.float64)
        y_pred = roll_np["value"][act_np].astype(np.float64)
        var_y = float(np.var(y_true))
        explained_var = 1.0 - float(np.var(y_true - y_pred)) / max(var_y, 1e-8)
        ret_q = [round(float(x), 2) for x in np.percentile(y_true, [10, 50, 90])]
    else:
        explained_var = 0.0
        ret_q = [0.0, 0.0, 0.0]

    return {
        "det_comp": det_comp,
        "mode_mi": round(mode_mi, 4),
        "h_cond": round(h_cond, 4),
        "h_marg": round(h_marg, 4),
        "mu_sep": round(mu_sep, 4),
        "switch_rate": round(switch_rate, 3),
        "explained_var": round(explained_var, 4),
        "ret_p10_p50_p90": ret_q,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--source-ckpt", type=Path, default=None, help="Defaults to cfg['chase'] (chase/best.pt).")
    parser.add_argument("--pool", type=Path, default=None, help="Defaults to configs/league/pool_2773_v2.json.")
    parser.add_argument("--coord-mode", choices=("absolute", "relative"), default="absolute")
    parser.add_argument("--ppo-workers", type=int, default=14)
    parser.add_argument("--ppo-steps", type=int, default=35840)
    parser.add_argument("--rollout-len", type=int, default=64)
    parser.add_argument("--horizon-s", type=int, default=360)
    parser.add_argument("--mode-hold-ticks", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--bal-coef", type=float, default=0.05)
    parser.add_argument("--duration-credit", action="store_true")
    parser.add_argument("--option-value", action="store_true")
    parser.add_argument("--learned-termination", action="store_true")
    parser.add_argument("--twohot-critic", action="store_true")
    parser.add_argument("--cond-ramp-updates", type=int, default=0)
    parser.add_argument("--cond-ent-penalty", type=float, default=0.05)
    parser.add_argument("--cat-ent-coef", type=float, default=0.0)
    parser.add_argument("--mode-loss-scale", type=float, default=2.0)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--ent-min-scale", type=float, default=0.25)
    parser.add_argument("--clip-eps", type=float, default=0.18)
    parser.add_argument("--clip-v", type=float, default=0.50)
    parser.add_argument("--train-seed", type=int, default=DEFAULT_TRAIN_SEED)
    parser.add_argument("--peer-attention", action="store_true")
    parser.add_argument("--init-seed", type=int, default=0)
    parser.add_argument("--projection-mode", choices=("waypoint", "scoped"), default="waypoint")
    parser.add_argument("--balance-scope", choices=("minibatch", "rollout"), default="minibatch")
    parser.add_argument("--ppo-schedule", choices=("fixed", "adaptive"), default="fixed")
    parser.add_argument("--target-kl", type=float, default=0.028)
    parser.add_argument("--chunk-len", type=int, default=32)
    parser.add_argument("--minibatch-chunks", type=int, default=8)
    parser.add_argument("--no-central-deck", action="store_true")
    args = parser.parse_args()

    args.duration_credit |= args.option_value or args.learned_termination
    if args.learned_termination and args.mode_hold_ticks <= 3:
        parser.error("termination requires hold > 3")
    if args.cond_ramp_updates < 0 or (args.twohot_critic and args.peer_attention):
        parser.error("require nonnegative ramp and separate network ablations")
    if args.twohot_critic:
        args.clip_v = None
    if not 0 <= args.train_seed < 2**32:
        parser.error("--train-seed must fit uint32")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required!")

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    random.seed(args.train_seed)
    np.random.seed(args.train_seed)
    torch.manual_seed(args.train_seed)
    torch.cuda.manual_seed_all(args.train_seed)

    base_cfg = json.loads((ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json").read_text(encoding="utf-8"))
    pool_cfg, pool_path = load_training_pool(args.pool)
    src_ckpt = args.source_ckpt or Path(base_cfg["chase"])
    keep_deck = not bool(args.no_central_deck)
    if not keep_deck and args.projection_mode == "scoped":
        parser.error("scoped requires central deck")
    base_cfg["projection_mode"] = args.projection_mode
    base_cfg["train_seed"] = args.train_seed

    model = build_v3_multiroute_model(
        src_ckpt,
        coord_mode=args.coord_mode,
        critic_norm=True,
        gate_mlp=True,
        num_components=4,
        init_seed=args.init_seed, peer_attention=args.peer_attention, twohot_critic=args.twohot_critic,
        duration_credit=args.duration_credit, option_value=args.option_value,
        learned_termination=args.learned_termination,
    ).cuda()
    scheduler = AdaptivePPOScheduler(args.ppo_schedule, args.target_kl)
    metadata = provenance(pool_path, model.transfer_report)
    metadata["arena_files"] = {name: digest(TUNNEL_RUNTIME / name) for name in (
        "simulation/target/release/rmuc-sim", "config/rules.json", "rmuc_arena/sdk.py"
    )}
    experiment = dict(projection_mode=args.projection_mode, balance_scope=args.balance_scope,
                      mask_semantics="pre_action_v1")
    experiment.update(train_seed=args.train_seed, init_seed=args.init_seed,
                      first_episode_seed=episode_seed(base_cfg, 0))
    experiment.update(cond_ramp_updates=args.cond_ramp_updates, effective_clip_v=args.clip_v)
    metadata.update(duration_credit=args.duration_credit, option_value=args.option_value,
                    learned_termination=args.learned_termination, mode_hold_ticks=args.mode_hold_ticks)
    metadata["twohot_critic"] = args.twohot_critic
    metadata["peer_attention"] = args.peer_attention
    metadata.update(experiment)
    metadata["corridor_sha256"] = hashlib.sha256((ROOT / "rm_rl/tunnel_sentry7/corridor.py").read_bytes()).hexdigest()
    return_normalizer = RunningReturnNormalizer(min_std=1.0).cuda()

    fast_params, base_params, critic_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("critic."):
            critic_params.append(p)
        elif name.startswith(("mdn.", "option_q.", "termination.", "mode_gate.", "peer_entity.", "peer_update.", "coord.", "encoder.tactical.")):
            fast_params.append(p)
        elif args.coord_mode == "absolute" and name.startswith("actor."):
            p.requires_grad_(False)  # Keep zeroed legacy relative residual frozen!
        else:
            base_params.append(p)
    ppo_opt = torch.optim.Adam(
        [
            {"params": base_params, "lr": args.lr * 0.35},
            {"params": fast_params, "lr": args.lr},
            {"params": critic_params, "lr": args.lr * 3.5},
        ]
    )
    critic_opt = torch.optim.Adam(model.critic.parameters(), lr=1.0e-3)

    sig = hashlib.sha256(
        json.dumps(
            {
                "schema": "tunnel_multiroute7_v3",
                "model_slot": 2773,
                "coord_mode": args.coord_mode,
                "critic_norm": True,
                "gate_mlp": True,
                "keep_central_deck": keep_deck,
                "rules_sha": digest(TUNNEL_RUNTIME / "config/rules.json"),
                "src": digest(src_ckpt),
                "pool": digest(pool_path),
                "provenance": metadata,
                "scheduler": scheduler.state_dict(),
                "lr": args.lr,
                "steps": args.ppo_steps,
                "bal_coef": args.bal_coef,
                "cond_ent_penalty": args.cond_ent_penalty,
                "mode_loss_scale": args.mode_loss_scale,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    write(
        out_root / "manifest.json",
        {
            "signature": sig,
            **experiment,
            "peer_attention": args.peer_attention,
            "twohot_critic": args.twohot_critic,
            "schema": "tunnel_multiroute7_v3",
            "sentry_model": "2773 S27-T Team Folding Omni Sentry",
            "coord_mode": args.coord_mode,
            "critic_norm": True,
            "gate_mlp": True,
            "keep_central_deck": keep_deck,
            "runtime": str(TUNNEL_RUNTIME),
            "role_ranges_m": ROLE_RANGE_M,
            "gpu": torch.cuda.get_device_name(0),
            "pool_path": str(pool_path),
            "provenance": metadata,
            "scheduler": scheduler.state_dict(),
            "opponents": len(pool_cfg["opponents"]),
            "teammates": len(pool_cfg["teammates"]),
            "source_ckpt": str(src_ckpt),
            "ppo_core": {
                "clip_eps": args.clip_eps,
                "clip_v": args.clip_v,
                "target_kl": args.target_kl,
                "bal_coef": args.bal_coef,
                "cond_ent_penalty": args.cond_ent_penalty,
                "cat_ent_coef": args.cat_ent_coef,
                "mode_loss_scale": args.mode_loss_scale,
                "ent_coef": args.ent_coef,
            },
        },
    )

    workers = int(args.ppo_workers)
    rollout_len = int(args.rollout_len)
    mode_hold_ticks = max(1, int(args.mode_hold_ticks))
    batch_steps = workers * rollout_len
    critic_warmup = batch_steps * 3
    best_min_steps = batch_steps * 12
    total_steps = int(args.ppo_steps)
    gamma, gae_lam = 0.99, 0.95

    print(
        f"[TUNNEL-V3-2773] Launching {workers} workers × {len(pool_cfg['opponents'])} opponents × {len(pool_cfg['teammates'])} teammates | "
        f"coord={args.coord_mode} critic_norm=True gate_mlp=True MI(bal={args.bal_coef},cond={args.cond_ent_penalty},mscale={args.mode_loss_scale}) | "
        f"target={total_steps} steps on {torch.cuda.get_device_name(0)}",
        flush=True,
    )
    env_pool = ParallelTunnelPool(
        base_cfg,
        pool_cfg,
        num_workers=workers,
        horizon_s=int(args.horizon_s),
        keep_central_deck=keep_deck,
        coord_mode=args.coord_mode,
    )
    best_ckpt = out_root / "tunnel_forward_best.pt"
    final_ckpt = out_root / "tunnel_forward_final.pt"
    best_ema = float("-inf")
    ema_rew: float | None = None
    logs = []
    steps = 0
    t0 = time.monotonic()

    def _norm_state_cpu() -> dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in return_normalizer.state_dict().items()}

    try:
        rows = env_pool.initial
        hidden = torch.zeros(workers, model.hidden)
        active_comp = torch.zeros(workers, dtype=torch.long)
        hold_left = np.zeros(workers, dtype=np.int32)
        while steps < total_steps:
            critic_only = steps < critic_warmup
            shadow = copy.deepcopy(model).cpu().eval()
            roll = {
                k: []
                for k in (
                    "obs", "privileged", "hidden", "start", "action", "logp", "value", "reward",
                    "done", "active", "comp", "mode_dec", "x", "y", "in_pocket", "stuck",
                    "folded", "cool_buff", "in_deck", "over_deep",
                )
            }

            if args.duration_credit:
                roll.update(gate_lp=[], old_pi=[])
            if args.learned_termination:
                roll.update(previous=[], eligible=[], terminate=[], term_lp=[])
            for _ in range(rollout_len):
                obs = np.stack([r["obs"] for r in rows])
                priv = np.stack([r["privileged"] for r in rows])
                starts = np.array([r["rnn_reset"] for r in rows], dtype=np.float32)
                mode_dec = ((starts > 0.5) | (hold_left <= 0)).astype(np.float32)
                with torch.no_grad():
                    pi_l, mu, lstd, val, nh = shadow.forward_mdn(
                        torch.from_numpy(obs)[None],
                        hidden,
                        torch.from_numpy(priv)[None],
                        torch.from_numpy(starts)[None],
                    )
                    if args.learned_termination:
                        from rm_rl.ally_coord7.options import termination_logits
                        eligible = (mode_dec == 0) & (hold_left <= mode_hold_ticks - 3)
                        beta = termination_logits(shadow, torch.from_numpy(obs), active_comp)
                        dist = torch.distributions.Bernoulli(logits=beta)
                        terminate = dist.sample() * torch.from_numpy(eligible)
                        roll["previous"].append(active_comp.numpy().copy())
                        roll["eligible"].append(eligible)
                        roll["terminate"].append(terminate.numpy())
                        roll["term_lp"].append(dist.log_prob(terminate).numpy())
                        mode_dec = np.maximum(mode_dec, terminate.numpy())
                    sampled_comp = torch.distributions.Categorical(logits=pi_l[0].float()).sample()
                    dec_bool = torch.from_numpy(mode_dec > 0.5)
                    active_comp = torch.where(dec_bool, sampled_comp, active_comp)
                    hold_left = np.where(mode_dec > 0.5, mode_hold_ticks, hold_left) - 1

                    if args.duration_credit:
                        roll["old_pi"].append(pi_l[0].softmax(-1).numpy())
                        roll["gate_lp"].append(pi_l[0].log_softmax(-1).gather(1, active_comp[:,None])[:,0].numpy())
                    idx_2 = active_comp[:, None, None].expand(workers, 1, 2)
                    mu_k = mu[0].gather(1, idx_2).squeeze(1)
                    std_k = lstd[0].gather(1, idx_2).squeeze(1).exp()
                    act_t = torch.normal(mu_k, std_k)
                    lp_t = hierarchical_log_prob(pi_l[0], mu[0], lstd[0], act_t, active_comp, torch.from_numpy(mode_dec))
                    act_np = act_t.numpy()
                following = env_pool.step(act_np)
                rewards = np.array([r["reward"] for r in following], dtype=np.float32)
                for j, r in enumerate(following):
                    if r.get("truncated"):
                        with torch.no_grad():
                            _, _, _, tv, _ = shadow.forward_mdn(
                                torch.from_numpy(r["terminal_obs"])[None, None],
                                nh[j : j + 1],
                                torch.from_numpy(r["terminal_privileged"])[None, None],
                                torch.tensor([[float(r["terminal_reset"])]]),
                            )
                        rewards[j] += gamma * float(tv)
                step_d = {
                    "obs": obs,
                    "privileged": priv,
                    "hidden": hidden.numpy(),
                    "start": starts,
                    "action": act_np,
                    "logp": lp_t.numpy(),
                    "value": val[0].numpy(),
                    "reward": rewards,
                    "done": np.array([r["done"] for r in following], dtype=np.float32),
                    "active": np.array([r["action_active"] for r in following], dtype=np.float32),
                    "comp": active_comp.numpy().copy(),
                    "mode_dec": mode_dec,
                    "x": np.array([r["x"] for r in following], dtype=np.float32),
                    "y": np.array([r["y"] for r in following], dtype=np.float32),
                    "in_pocket": np.array([r["in_pocket"] for r in following], dtype=np.float32),
                    "stuck": np.array([r.get("stuck", False) for r in following], dtype=np.float32),
                    "folded": np.array([r.get("folded", 0.0) for r in following], dtype=np.float32),
                    "cool_buff": np.array([r.get("cool_buff", 0.0) for r in following], dtype=np.float32),
                    "in_deck": np.array([r.get("in_deck", 0.0) for r in following], dtype=np.float32),
                    "over_deep": np.array([r.get("over_deep", 0.0) for r in following], dtype=np.float32),
                }
                for k, v in step_d.items():
                    roll[k].append(v)
                hidden = nh.detach()
                rows = following

            with torch.no_grad():
                _, _, _, bootstrap, _ = shadow.forward_mdn(
                    torch.from_numpy(np.stack([r["obs"] for r in rows]))[None],
                    hidden,
                    torch.from_numpy(np.stack([r["privileged"] for r in rows]))[None],
                    torch.tensor([[float(r["rnn_reset"]) for r in rows]]),
                )
            roll_np = {k: np.stack(v) for k, v in roll.items()}
            raw_adv, returns = advantages(
                roll_np["reward"], roll_np["value"], roll_np["done"], bootstrap[0].numpy(), gamma, gae_lam
            )
            if args.duration_credit:
                from rm_rl.ally_coord7.options import option_targets
                boot = bootstrap[0].numpy().copy()
                boot[[bool(r["rnn_reset"]) for r in rows]] = 0.
                roll_np["option_target"] = option_targets(roll_np, boot, gamma)
            act_mask = roll_np["active"] > 0.5

            obs_t = torch.as_tensor(roll_np["obs"], device="cuda")
            priv_t = torch.as_tensor(roll_np["privileged"], device="cuda")
            start_t = torch.as_tensor(roll_np["start"], device="cuda")
            h0_t = torch.as_tensor(roll_np["hidden"][0], device="cuda")
            mdec_t = torch.as_tensor(roll_np["mode_dec"], device="cuda")
            ret_t = torch.as_tensor(returns, device="cuda")
            mask_t = torch.as_tensor(roll_np["active"], device="cuda")
            denom = mask_t.sum().clamp_min(1.0)

            model.train()
            if critic_only:
                return_normalizer.update(ret_t, mask_t)
                v_losses, raw_errors = [], []
                for _ in range(10):
                    _, _, _, val, _, bins = model.forward_mdn(obs_t, h0_t, priv_t, start_t, return_bins=True)
                    if args.twohot_critic:
                        valid = mask_t.bool()
                        if not valid.any():
                            break
                        v_loss = model.critic[-1].loss(bins, ret_t, valid)
                        raw_errors.append(float((val.detach()[valid] - ret_t[valid]).square().mean()))
                    else:
                        v_loss = 0.5 * ((val - ret_t).square() * mask_t).sum() / denom
                    critic_opt.zero_grad(set_to_none=True)
                    v_loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1.0)
                    critic_opt.step()
                    v_losses.append(float(v_loss.detach()))
                ppo_stats = {
                    "value_loss": float(fmean(v_losses)) if v_losses else 0.0,
                    "raw_value_mse": fmean(raw_errors) if raw_errors else (float(fmean(v_losses) * 2.0) if v_losses else 0.0),
                    "approx_kl": 0.0,
                    "clip_frac": 0.0,
                    "actor_grad_norm": 0.0,
                    "critic_grad_norm": 0.0,
                    "grad_norm": 0.0,
                    "early_stopped": False,
                    "updates": len(v_losses),
                    "mode_mi": 0.0,
                }
            else:
                prog = min(1.0, max(0.0, (steps - critic_warmup) / max(1, total_steps - critic_warmup)))
                decay = 0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * prog))
                ent_now = args.ent_coef * (args.ent_min_scale + (1.0 - args.ent_min_scale) * 0.5 * (1.0 + math.cos(math.pi * prog)))
                lr, ent_now, bal, cond = scheduler.values(
                    args.lr, ent_now, args.bal_coef, args.cond_ent_penalty)
                ppo_opt.param_groups[0]["lr"] = lr * 0.35 * decay
                ppo_opt.param_groups[1]["lr"] = lr * decay
                ppo_opt.param_groups[2]["lr"] = lr * 3.5 * decay
                cond = ramp_penalty(cond, (steps - critic_warmup) // batch_steps, args.cond_ramp_updates)
                ppo_cfg = PPOConfig(
                    balance_scope=args.balance_scope,
                    epochs=4,
                    chunk_len=int(args.chunk_len),
                    minibatch_chunks=int(args.minibatch_chunks),
                    clip_eps=float(args.clip_eps),
                    clip_v=args.clip_v,
                    huber_delta=1.0,
                    value_coef=0.5,
                    ent_coef=float(ent_now),
                    bal_coef=float(bal),
                    max_grad_norm=0.5,
                    target_kl=float(args.target_kl),
                    cat_ent_coef=float(args.cat_ent_coef),
                    cond_ent_penalty=float(cond),
                    mode_loss_scale=float(args.mode_loss_scale),
                    critic_max_grad_norm=0.5,
                )
                ppo_batch = dict(roll_np, returns=returns, advantages=raw_adv, old_values=roll_np["value"])
                ppo_stats = ppo_update_step(model, ppo_opt, ppo_batch, ppo_cfg, normalizer=return_normalizer)
                scheduler.step(ppo_stats)

            diag = compute_mdn_and_critic_diagnostics(model, obs_t, h0_t, start_t, mask_t, mdec_t, roll_np, returns)

            steps += batch_steps
            mean_rew = round(float(roll_np["reward"].mean()), 4)
            xs_a = roll_np["x"][act_mask] if act_mask.any() else roll_np["x"].reshape(-1)
            ys_a = roll_np["y"][act_mask] if act_mask.any() else roll_np["y"].reshape(-1)
            pk_a = roll_np["in_pocket"][act_mask] if act_mask.any() else roll_np["in_pocket"].reshape(-1)
            st_a = roll_np["stuck"][act_mask] if act_mask.any() else roll_np["stuck"].reshape(-1)
            fd_a = roll_np["folded"][act_mask] if act_mask.any() else roll_np["folded"].reshape(-1)
            cb_a = roll_np["cool_buff"][act_mask] if act_mask.any() else roll_np["cool_buff"].reshape(-1)
            dk_a = roll_np["in_deck"][act_mask] if act_mask.any() else roll_np["in_deck"].reshape(-1)
            od_a = roll_np["over_deep"][act_mask] if act_mask.any() else roll_np["over_deep"].reshape(-1)

            eh_pct = round(float(np.mean(xs_a > 14.0) * 100.0), 1)
            pk_pct = round(float(np.mean(pk_a > 0.5) * 100.0), 1)
            st_pct = round(float(np.mean(st_a > 0.5) * 100.0), 1)
            fd_pct = round(float(np.mean(fd_a > 0.5) * 100.0), 1)
            cb_pct = round(float(np.mean(cb_a > 0.5) * 100.0), 1)
            dk_pct = round(float(np.mean(dk_a > 0.5) * 100.0), 1)
            od_pct = round(float(np.mean(od_a > 0.5) * 100.0), 1)
            p90_x = round(float(np.percentile(xs_a, 90)), 2)
            lo_u = (
                round(float(np.mean(ys_a < 5.0) * 100), 0),
                round(float(np.mean((ys_a >= 5.0) & (ys_a < 8.5)) * 100), 0),
                round(float(np.mean(ys_a >= 8.5) * 100), 0),
            )

            if not critic_only:
                ema_rew = mean_rew if ema_rew is None else (0.78 * ema_rew + 0.22 * mean_rew)
            row_log = {
                "steps": steps,
                "elapsed_s": round(time.monotonic() - t0, 1),
                "phase": "critic_warmup" if critic_only else "tunnel_multiroute_v3",
                "mean_step_reward": mean_rew,
                "ema_reward": round(ema_rew, 4) if ema_rew is not None else None,
                "value_loss": round(float(ppo_stats["value_loss"]), 4),
                "raw_value_mse": round(float(ppo_stats["raw_value_mse"]), 4),
                "explained_var": diag["explained_var"],
                "ret_std": round(float(return_normalizer.std.item()), 3),
                "ret_p10_p50_p90": diag["ret_p10_p50_p90"],
                "approx_kl": round(float(ppo_stats["approx_kl"]), 5),
                "clip_frac": round(float(ppo_stats["clip_frac"]), 4),
                "actor_grad_norm": round(float(ppo_stats["actor_grad_norm"]), 3),
                "critic_grad_norm": round(float(ppo_stats["critic_grad_norm"]), 3),
                "early_stopped": bool(ppo_stats["early_stopped"]),
                "updates": int(ppo_stats["updates"]),
                "det_comp": diag["det_comp"],
                "mode_mi": diag["mode_mi"],
                "h_cond": diag["h_cond"],
                "h_marg": diag["h_marg"],
                "mu_sep": diag["mu_sep"],
                "switch_rate": diag["switch_rate"],
                "enemy_half_pct": eh_pct,
                "deck_pct": dk_pct,
                "over_deep_pct": od_pct,
                "pocket_pct": pk_pct,
                "stuck_pct": st_pct,
                "folded_pct": fd_pct,
                "cool_buff_pct": cb_pct,
                "p90_x": p90_x,
                "lanes_lo_mid_up": list(lo_u),
            }
            row_log["effective_cond_penalty"] = None if critic_only else float(cond)
            if args.duration_credit:
                renew = act_mask & (roll_np["mode_dec"] > .5)
                row_log["renewal_counts"] = np.bincount(roll_np["comp"][renew], minlength=4).tolist()
                row_log["mean_option_target"] = []
                for mode in range(4):
                    targets = roll_np["option_target"][renew & (roll_np["comp"] == mode)]
                    row_log["mean_option_target"].append(float(targets.mean()) if targets.size else None)
            if args.learned_termination:
                row_log["eligible"] = int(roll_np["eligible"][act_mask].sum())
                row_log["early_renewals"] = int(roll_np["terminate"][act_mask].sum())
            logs.append(row_log)
            print(
                f"[V3-2773] step={steps:5d}/{total_steps} ({row_log['elapsed_s']:5.0f}s) "
                f"r={mean_rew:+.3f} q50={diag['ret_p10_p50_p90'][1]:+.1f} vl={row_log['value_loss']:.3f} ev={diag['explained_var']:+.2f} "
                f"gn={row_log['actor_grad_norm']:.1f}/{row_log['critic_grad_norm']:.2f} "
                f"kl={row_log['approx_kl']:.4f}({'S' if row_log['early_stopped'] else 'U'}{row_log['updates']}) "
                f"MI={diag['mode_mi']:.3f} hc={diag['h_cond']:.2f} sep={diag['mu_sep']:.2f} | "
                f"eh={eh_pct:4.1f}% dk={dk_pct:4.1f}% od={od_pct:3.1f}% pk={pk_pct:3.1f}% p90x={p90_x:5.2f}m "
                f"lanes={int(lo_u[0])}/{int(lo_u[1])}/{int(lo_u[2])}% det={diag['det_comp']}",
                flush=True,
            )
            if not critic_only and steps >= best_min_steps and ema_rew is not None and ema_rew >= best_ema:
                best_ema = ema_rew
                save_ally_mdn_ckpt(
                    best_ckpt, model, base_cfg, sig,
                    steps=steps, mode_hold_ticks=mode_hold_ticks, ema_reward=round(ema_rew, 4),
                    det_comp=diag["det_comp"], mode_mi=diag["mode_mi"], enemy_half_pct=eh_pct,
                    deck_pct=dk_pct, pocket_pct=pk_pct, sentry_model=2773, keep_central_deck=keep_deck,
                    return_normalizer_state=_norm_state_cpu(), provenance=metadata, scheduler_state=scheduler.state_dict(), **experiment,
                )
            if steps in (batch_steps * 20, batch_steps * 30):
                save_ally_mdn_ckpt(
                    out_root / f"tunnel_forward_step{steps}.pt", model, base_cfg, sig,
                    steps=steps, mode_hold_ticks=mode_hold_ticks, ema_reward=round(ema_rew or 0.0, 4),
                    det_comp=diag["det_comp"], mode_mi=diag["mode_mi"], sentry_model=2773,
                    keep_central_deck=keep_deck, return_normalizer_state=_norm_state_cpu(), provenance=metadata, scheduler_state=scheduler.state_dict(), **experiment,
                )
            best_ema_json = None if not math.isfinite(best_ema) else round(best_ema, 4)
            write(out_root / "progress.json", {"steps": steps, "wall_s": round(time.monotonic() - t0, 1), "best_ema": best_ema_json, "logs": logs})
    finally:
        env_pool.close()

    save_ally_mdn_ckpt(
        final_ckpt, model, base_cfg, sig,
        steps=steps, mode_hold_ticks=mode_hold_ticks, ema_reward=round(ema_rew or 0.0, 4),
        det_comp=diag["det_comp"], mode_mi=diag["mode_mi"], enemy_half_pct=eh_pct,
        deck_pct=dk_pct, pocket_pct=pk_pct, sentry_model=2773, keep_central_deck=keep_deck,
        return_normalizer_state=_norm_state_cpu(), provenance=metadata, scheduler_state=scheduler.state_dict(), **experiment,
    )
    if not best_ckpt.exists():
        save_ally_mdn_ckpt(
            best_ckpt, model, base_cfg, sig,
            steps=steps, mode_hold_ticks=mode_hold_ticks, ema_reward=round(ema_rew or 0.0, 4),
            det_comp=diag["det_comp"], mode_mi=diag["mode_mi"], sentry_model=2773,
            keep_central_deck=keep_deck, return_normalizer_state=_norm_state_cpu(), provenance=metadata, scheduler_state=scheduler.state_dict(), **experiment,
        )
    best_ema_json = None if not math.isfinite(best_ema) else round(best_ema, 4)
    write(out_root / "summary.json", {"wall_s": round(time.monotonic() - t0, 1), "best_ema": best_ema_json, "logs": logs})
    print(f"\n[DONE] Tunnel-MultiRoute v3 2773 MDN-PPO finished in {time.monotonic() - t0:.1f}s -> {best_ckpt} / {final_ckpt}", flush=True)


if __name__ == "__main__":
    main()
