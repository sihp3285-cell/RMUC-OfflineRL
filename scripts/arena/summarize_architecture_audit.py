"""Read-only diagnostics for the December 2026 architecture review. Run from repo root."""
import argparse
from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from rm_rl.continuous_scratch.model import SELF_X, SELF_Y, decode_tensor
from rm_rl.goal_contract7.task import GOAL_FIELDS
from rm_rl.radar_stability.policy import StableController
from rm_rl.recovery_supervisor7.boundary import Boundary
from scripts.arena.audit_recovery_architecture import ARMS, GROUPS, WIDTH

RUNS = Path("rm_runs")
BASE = RUNS / "sentryweave_paired_arena_20261124"
NEAR = RUNS / "radar27_goal_contract7_near_ppo_resume3/recovery/ppo"
DEMOS = RUNS / "radar27_goal_contract7_aggressive_v2/recovery/stages/near/demonstrations"


def read(path):
    return json.loads(path.read_text())


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Changed input {path}")


def paired(folder):
    rows = read(folder / "eval_results.json")
    index = {(r["group"], r["seed"], r["side"], r["variant"]): r for r in rows}
    expected = len(GROUPS) * 8 * 2 * len(ARMS)
    if len(rows) != expected or len(index) != expected:
        raise ValueError("Incomplete or duplicate station rows")
    out = {}
    for group, first in GROUPS.items():
        results = []
        for seed in range(first, first + 8):
            for side in ("red", "blue"):
                batch = [index[group, seed, side, a] for a in ARMS]
                for key in ("spawn", "heading", "start_s", "first_observation_sha256"):
                    if any(r[key] != batch[0][key] for r in batch):
                        raise ValueError(f"Unmatched {key} at {seed} {side}")
                results.append([int(r["passed"]) for r in batch])
        passes = np.asarray(results)
        delta = passes - passes[:, :1]
        out[group] = dict(arms=ARMS, paired_rows=len(results), passed=passes.sum(0).tolist(),
                          gained=(delta > 0).sum(0).tolist(), lost=(delta < 0).sum(0).tolist(),
                          mirror_disagreement=(passes[::2] != passes[1::2]).sum(0).tolist(),
                          any_pass=int(passes.max(1).sum()), red_blue_by_layout=passes.reshape(8, 2, -1).tolist())
    return out


def trace_counts():
    counts = defaultdict(Counter)
    matches = []
    for pair in read(RUNS / "radar_stability_20261124/validated.json")["pairs"]:
        run = pair["stable"]
        path = Path(run["trace"])
        verify(path, run["trace_sha256"])
        game = Counter()
        with gzip.open(path) as stream:
            for line in stream:
                t = json.loads(line)
                b = t["boundary"] or {}
                source = t["decision"]["supervision"]["action_source"]
                for c in (counts["all"], counts[source], game):
                    c["decisions"] += 1
                    c["goal_present"] += t["goal"] is not None
                    for field in ("task_override", "task_failed", "projected", "route_unavailable", "effective_invalid"):
                        c[field] += bool(b.get(field))
                    c["no_route_and_no_goal"] += bool(b.get("route_unavailable")) and t["goal"] is None
        matches.append(dict(profile=pair["profile"], **pair["job"], **game))
    return dict(by_source=counts, matches=matches)


def rejected_history(config):
    # First request has a valid endpoint, but the route planner returns no route.
    guard = SimpleNamespace(boxes=[], margin=.3, valid=lambda p: True)
    task = SimpleNamespace(kind="recovery", phase="transit", inside=False, last_progress=0.,
                           planner=SimpleNamespace(route=lambda a, b: None))
    boundary = Boundary(config, task)
    features = np.zeros(318, np.float32)
    features[SELF_X:SELF_X+2] = [.25, 1]
    features[SELF_Y:SELF_Y+2] = [.5, 1]
    goal = boundary.apply(features, [5., 5.], 1., guard)
    obs = boundary.vector(features, 2.)
    return dict(published=goal is not None, route_unavailable=boundary.last.get("route_unavailable", False),
                next_current_valid=float(obs[320]), next_rejected=float(obs[328]))


@torch.inference_mode()
def model_checks(config):
    original = StableController(config)
    model = original.models["recovery"]
    wide_path = WIDTH / "tuned256.pt"
    verify(wide_path, read(WIDTH / "training.json")["tuned256"]["sha256"])
    wide = StableController(dict(config, candidate_recovery=str(wide_path)))
    selected = read(DEMOS / "selected.json")
    episodes = []
    for row in selected:
        path = Path(row["data_file"])
        verify(path, row["data_sha256"])
        with np.load(path) as data:
            episodes.append({k: torch.from_numpy(data[k]) for k in ("obs", "start", "weight")})
    obs, starts, weights = [pad_sequence([e[k] for e in episodes]) for k in ("obs", "start", "weight")]
    valid = weights > 0
    layout_error = None
    try:
        wide.models["recovery"](obs[:1, :1], wide.h["recovery"])
    except RuntimeError as exc:
        if "Expected hidden size" not in str(exc):
            raise
        layout_error = str(exc)

    def forward(net, x, flags=starts):
        dist = net(x, torch.zeros(len(episodes), net.hidden), starts=flags)[0]
        return decode_tensor(dist.mean, x)[valid]

    folded = copy.deepcopy(model)
    block = folded.rnn.weight_ih_l0[:, -32:]
    folded.rnn.bias_ih_l0.add_(block @ folded.map_encoder(folded.map_grid)[0])
    block.zero_()
    reference = forward(model, obs)
    changes = {}
    for lo, hi in [(318, 334), (334, 366)]:
        x = obs.clone()
        x[..., lo:hi] = obs[valid][:, lo:hi].mean(0)
        changes[f"mean_fill_{lo}_{hi-1}"] = (forward(model, x) - reference).norm(dim=-1).mean().item()
    changes["reset_each_step"] = (forward(model, obs, torch.ones_like(starts)) - reference).norm(dim=-1).mean().item()
    spans = np.ptp(obs[valid].numpy()[:, 334:], axis=0)
    return dict(parameters={k: sum(p.numel() for p in m.parameters()) for k, m in original.models.items()},
                wide_load_error=layout_error, episodes=len(episodes), positive_weight_rows=int(valid.sum()),
                constant_task_fields=[k for k, span in zip(GOAL_FIELDS, spans) if span < 1e-6],
                mean_proposal_delta_m=changes,
                map_fold_max_delta_m=(forward(folded, obs) - reference).norm(dim=-1).max().item())


def training_checks():
    online = RUNS / "radar_recovery_online_20261123"
    anchors = read(online / "protocol.json")["dataset_hashes"]
    for name, sha in anchors.items():
        verify(DEMOS / "episodes" / name, sha)
    failed = sum(not r["success"] for r in read(DEMOS / "all_attempts.json")
                 if Path(r["data_file"]).name in anchors)
    dev = read(NEAR / "checks/8192/results.json")
    return dict(online_anchors=len(anchors), failed_anchors=failed, dev_steps=sum(r["decisions"] for r in dev),
                dev_overrides=sum(r["metrics"]["execution_counts"]["task_override"] for r in dev),
                dev_mean_override_fraction=read(NEAR / "checks/8192/summary.json")["task_override_fraction"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read(BASE / "plan.json")["config"]
    hashes = read(BASE / "manifest.json")["hashes"]
    for key in ("chase", "current_recovery", "candidate_recovery"):
        verify(Path(config[key]), hashes[config[key]])
    report = dict(station=paired(args.folder), stability=trace_counts(), training=training_checks(),
                  rejected_history=rejected_history(config), models=model_checks(config))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
