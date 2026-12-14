"""Verify the navigation relay and 374-input warm start in unarmed native Arena."""
import argparse
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.model import load as load_original
from rm_rl.goal_contract7.task import OBS_DIM as LEGACY_DIM
from rm_rl.radar_service_feedback import model
from rm_rl.radar_service_feedback.relay import FEATURE_NAMES, INTERACTION_HEADER, POSE_RELAY_BODY
from rm_rl.radar_service_feedback.simulator import ProtocolAdapter
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter as OriginalAdapter
from scripts.arena import train_recovery_online as bench


class AuditedAdapter(ProtocolAdapter):
    def __init__(self, config, team, seed, module_mount_deg):
        super().__init__(config, team, seed, module_mount_deg=module_mount_deg)
        self.original = OriginalAdapter(config, team, seed)
        self.equal_frames = 0

    def observe(self, frame):
        current = super().observe(frame)
        previous = self.original.observe(frame)
        np.testing.assert_array_equal(current, previous)
        self.equal_frames += 1
        return current


class AuditedStation(bench.StationEnv):
    def make_radar(self, config, side, seed):
        return AuditedAdapter(config, side, seed, self.module_mount_deg)


def sha(data):
    return hashlib.sha256(data.tobytes()).hexdigest()


def case(config, original, widened, side, yaw):
    arena = AuditedStation(config, service_feedback=True, module_mount_deg=0.)
    try:
        row = arena.reset('adjacent', 23113608, side, heading_offset_deg=yaw)
        original_hidden = torch.zeros(1, original.hidden)
        widened_hidden = torch.zeros_like(original_hidden)
        first = None
        max_error_m = 0.
        velocity_steps = 0
        steps = 0
        while not row.get('done') and steps < 12:
            extended = row['obs']
            assert extended.shape == (model.OBS_DIM,)
            old, added = extended[:LEGACY_DIM], extended[LEGACY_DIM:]
            now = arena.native.frame['time']
            if first is None:
                first = dict(legacy_sha256=sha(old), augmented_sha256=sha(extended),
                             added=added.tolist(), timestamp_s=now)
                assert added[2] == 1. and added[6] == 0.
            velocity_steps += int(added[6] > .5)
            with torch.inference_mode():
                a, _, original_hidden = original(torch.from_numpy(old)[None, None], original_hidden)
                b, _, widened_hidden = widened(torch.from_numpy(extended)[None, None], widened_hidden)
            old_target = decode(a.mean[0, 0].numpy(), old)
            new_target = decode(b.mean[0, 0].numpy(), extended)
            max_error_m = max(max_error_m, math.dist(old_target, new_target))
            assert max_error_m < 1e-5
            row = arena.step(new_target)
            steps += 1
        return dict(side=side, yaw_offset_deg=yaw, first=first, observed_frames=arena.radar.equal_frames,
                    compared_decisions=steps, valid_velocity_decisions=velocity_steps, max_goal_error_m=max_error_m)
    finally:
        arena.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(20261123)
    c = bench.configuration(16)
    source = c['candidate_recovery']
    args.out.mkdir(parents=True, exist_ok=False)

    original, _ = load_original(source)
    candidate = model.migrate(source)
    checkpoint = args.out/'warm_start.pt'
    model.save(checkpoint, candidate, bench.digest(source))
    restored = model.load(checkpoint)
    cases = [case(c, original, restored, side, yaw) for side in ('red', 'blue') for yaw in (0, -45)]
    for a, b in zip(cases[::2], cases[1::2]):
        assert a['first']['legacy_sha256'] == b['first']['legacy_sha256']
        assert a['first']['augmented_sha256'] != b['first']['augmented_sha256']
        assert all(r['valid_velocity_decisions'] > 0 for r in (a, b))
    digest = bench.digest(checkpoint)
    bench.write_json(args.out/'RESULT.json', dict(
        schema=model.SCHEMA, input_dim=model.OBS_DIM, additional_fields=list(FEATURE_NAMES),
        baseline_sha256=bench.digest(source), checkpoint_sha256=digest,
        simulated_mount_offset_deg=0., position_source_hz=1.,
        interaction_data_length=INTERACTION_HEADER.size+POSE_RELAY_BODY.size,
        new_model_training_steps=0, cases=cases,
        accumulated_frames=sum(r['observed_frames'] for r in cases),
        compared_decisions=sum(r['compared_decisions'] for r in cases),
        max_goal_error_m=max(r['max_goal_error_m'] for r in cases)))
    print((args.out/'RESULT.json').read_text(), flush=True)


if __name__ == '__main__':
    main()
