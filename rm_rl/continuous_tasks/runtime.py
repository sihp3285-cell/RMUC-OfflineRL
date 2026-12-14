"""Persistent worker processes. Completed updates resume; partial worlds restart."""
import multiprocessing as mp
import traceback
import numpy as np
from .env import Env


def worker(pipe, c, index, count, phase, seed_offset):
    env = None
    def reset():
        nonlocal count
        serial = count * c['workers'] + index
        count += 1
        return env.reset(c['train_seed_start'] + seed_offset + serial,
                         ('red', 'blue')[(serial // c['workers'] + index) % 2], phase)
    try:
        env = Env(c); pipe.send(dict(ok=True, value=reset()))
        while True:
            op, payload = pipe.recv()
            if op == 'close': break
            if op != 'step': raise ValueError(op)
            result = env.step(payload)
            if result['done']:
                active = result['decision_active']
                result['terminal_obs'] = result['obs']
                result['terminal_privileged'] = result['privileged']
                result['terminal_reset'] = result['rnn_reset']
                result.update(reset())
                result['decision_active'] = active
            result['episode_count'] = count
            pipe.send(dict(ok=True, value=result))
    except EOFError:
        pass
    except BaseException:
        try: pipe.send(dict(ok=False, error=traceback.format_exc()))
        except (OSError, EOFError): pass
    finally:
        if env is not None: env.close()
        pipe.close()


class Parallel:
    def __init__(self, c, phase, seed_offset=0, counts=None):
        ctx = mp.get_context('spawn'); self.pipes = []; self.processes = []
        counts = counts or [0] * c['workers']
        try:
            for i in range(c['workers']):
                a, b = ctx.Pipe()
                p = ctx.Process(target=worker, args=(b, c, i, counts[i], phase, seed_offset), daemon=True)
                p.start(); b.close(); self.pipes.append(a); self.processes.append(p)
            self.initial = self.receive()
        except BaseException:
            self.close(); raise

    def receive(self):
        rows = []
        for pipe in self.pipes:
            if not pipe.poll(180): raise TimeoutError('Integrated training worker timed out')
            result = pipe.recv()
            if not result['ok']: raise RuntimeError(result['error'])
            rows.append(result['value'])
        return rows

    def step(self, goals):
        for pipe, goal in zip(self.pipes, goals): pipe.send(('step', goal))
        return self.receive()

    def close(self):
        for pipe in self.pipes:
            try: pipe.send(('close', None))
            except (OSError, EOFError, BrokenPipeError): pass
        for p in self.processes:
            p.join(timeout=5.)
            if p.is_alive(): p.terminate(); p.join(timeout=3.)
        for pipe in self.pipes: pipe.close()


def stack(rows, name):
    return np.stack([r[name] for r in rows])
