"""Timed replay through Arena-1 CombatPort. No Match, no actuation or training."""
import argparse
import asyncio
import json
import time
import threading
from pathlib import Path

import numpy as np
import torch

from rm_rl.ally_coord7.mode_diag import load_sequence
from rm_rl.ally_coord7.model import load_ally_mdn_ckpt
from rm_rl.continuous_tasks.common import ROOT, digest
from rm_rl.tunnel_sentry7.runtime import setup_tunnel_runtime, TUNNEL_RUNTIME
from scripts.arena.stock_cases211 import MODELS


def measure(model, data, count, delay_ms=0, ttl=4, period=20):
    setup_tunnel_runtime()
    from rmuc_arena.combat import CombatPort, Harness, DT, POLICY_INTERVAL
    if (not 0 < count <= len(data["obs374"]) or delay_ms < 0 or ttl < 0
            or period < POLICY_INTERVAL or period % POLICY_INTERVAL):
        raise ValueError("invalid replay settings")
    samples, applied = [], []
    ready = threading.Event()

    async def run(session):
        torch.set_num_threads(1)
        h = torch.zeros(1, model.hidden)
        previous = -1
        ready.set()
        async for packet in session.observations():
            i, basis = packet["index"], packet["tick"]
            span = slice(previous+1, i+1)
            previous = i
            if (data["mdn_reset"][span].any() or data["rnn_reset"][span].any()
                    or not data["chase_active"][span].all()):
                h = torch.zeros(1, model.hidden)
            if not data["chase_active"][i]:
                continue
            start = time.perf_counter()
            with torch.inference_mode():
                x = torch.tensor(packet["obs374"], dtype=torch.float32)[None,None]
                logits, mu, _, _, h = model.forward_mdn(x, h, starts=torch.zeros(1,1))
                mode = int(logits[0,0].argmax())
                if not torch.isfinite(mu).all():
                    raise ValueError("nonfinite actor")
            end = time.perf_counter()
            await asyncio.sleep(delay_ms/1000)
            # Empty snapshots exercise the official expiry and queue semantics.
            accepted = await session.send({}, based_on_tick=basis, seq=i, valid_until_tick=basis+ttl)
            samples.append(dict(tick=basis, mode=mode, infer_ms=(end-start)*1000,
                                arrival_ms=(time.perf_counter()-packet["published"])*1000,
                                accepted=accepted))

    port = CombatPort(Harness(run), "red", ["7"], "2027", 0)
    try:
        if not ready.wait(5):
            raise RuntimeError("combat controller unavailable")
        t0 = time.perf_counter()
        late = []
        for tick in range(0, (count-1)*period+max(period,ttl+4,int(delay_ms/1000/DT)+8), POLICY_INTERVAL):
            due = t0 + tick*DT
            time.sleep(max(0, due-time.perf_counter()))
            late.append((time.perf_counter()-due)*1000)
            if port.sample(tick) is not None:
                applied.append(tick)
            i = tick//period
            if tick % period == 0 and i < count:
                port.publish(tick, json.dumps(dict(index=i,tick=tick,published=time.perf_counter(),
                                  obs374=data["obs374"][i].tolist()), allow_nan=False).encode())
    finally:
        port.close()
    stats, error = port.status()
    if error or stats["observations"] != count or len(samples) != int(data["chase_active"][:count].sum()):
        raise RuntimeError(error or f"incomplete replay {stats}")
    def summary(values):
        return dict(zip(("p50","p95","max"), map(float,np.percentile(values,[50,95,100])))) if values else None
    return dict(scope="CPU MDN replay, empty packets", period_ticks=period, ttl_ticks=ttl,
                injected_ms=delay_ms, dt=DT, stats=stats, applied_ticks=applied,
                inference_ms=summary([s["infer_ms"] for s in samples]),
                arrival_ms=summary([s["arrival_ms"] for s in samples]),
                scheduler_late_ms=summary(late), samples=samples)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--delay-ms", type=int, default=0)
    parser.add_argument("--ttl", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_sequence(args.sequence)
    if not data["chase_active"][:args.count].any():
        parser.error("need active chase samples")
    args.out.mkdir(parents=True, exist_ok=False)
    for name,(relative, sha) in MODELS.items():
        path = ROOT/'rm_runs'/relative
        if digest(path) != sha:
            raise ValueError(name)
        model, _ = load_ally_mdn_ckpt(path)
        result = measure(model, data, args.count, args.delay_ms, args.ttl)
        result.update(checkpoint=sha, sequence=digest(args.sequence),
                      combat=digest(TUNNEL_RUNTIME/'rmuc_arena/combat.py'))
        (args.out/(name+'.json')).write_text(json.dumps(result, indent=2))
        print(name, result['stats'], result['arrival_ms'])


if __name__ == '__main__':
    main()
