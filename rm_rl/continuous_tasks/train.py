"""Recurrent PPO continuation, with critics warmed to the new task reward."""
import copy
import json
import random
import time
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_scratch.train import load_model, save, advantages
from rm_rl.continuous_scratch.model import decode, decode_tensor
from rm_rl.continuous_scratch.boundary import legality_cost
from .common import write
from .env import Env
from .runtime import Parallel, stack
from .evaluate import evaluate, selection


def optimize(model, optimizer, c, roll, bootstrap, guard, critic_only=False):
    adv, returns = advantages(roll['reward'], roll['value'], roll['done'], bootstrap, c['gamma'], c['gae_lambda'])
    active = roll['active'] > .5
    observed = adv[active]
    adv = (adv - (observed.mean() if len(observed) else 0.)) / (observed.std() + 1e-8 if len(observed) else 1.)
    t, b = adv.shape; length = c['sequence']
    chunks = [(i, j) for i in range(0, t, length) for j in range(b)]
    metrics = []
    for _ in range(c['ppo_epochs']):
        random.shuffle(chunks); epoch_kls = []
        for offset in range(0, len(chunks), b):
            items = chunks[offset:offset + b]
            # Equal-length chunks; detached replay prefix refreshes recurrent
            # state under current weights without backpropagating through burn-in.
            losses = []; batch_values = []
            for i, j in items:
                start = max(0, i - c.get('burn_in', 16))
                h = torch.from_numpy(roll['hidden'][start, j:j+1])
                if start < i:
                    with torch.no_grad():
                        _, _, h = model(torch.from_numpy(roll['obs'][start:i, j:j+1]), h,
                                        starts=torch.from_numpy(roll['start'][start:i, j:j+1]))
                end = min(t, i + length)
                take = lambda key: torch.from_numpy(roll[key][i:end, j:j+1])
                obs = take('obs'); mask = take('active'); denominator = mask.sum().clamp_min(1.)
                dist, value, _ = model(obs, h, take('privileged'), take('start'))
                ratio = (dist.log_prob(take('latent')) - take('logp')).exp()
                a = torch.from_numpy(adv[i:end, j:j+1]); target = torch.from_numpy(returns[i:end, j:j+1])
                policy = -(torch.minimum(ratio * a, ratio.clamp(1-c['clip'], 1+c['clip']) * a) * mask).sum() / denominator
                critic = .5 * (value - target).square().mean()
                entropy = (dist.exploration_bonus() * mask).sum() / denominator
                geometry = (legality_cost(decode_tensor(dist.mean, obs), guard) * mask).sum() / denominator
                actor = policy - c['entropy_coefficient'] * entropy + c['legality_coefficient'] * geometry
                losses.append(critic if critic_only else critic + actor)
                with torch.no_grad():
                    logratio = dist.log_prob(take('latent')) - take('logp')
                    kl = (((ratio-1)-logratio) * mask).sum() / denominator
                    batch_values.append([policy.item(), critic.item(), entropy.item(), kl.item(), geometry.item()])
                    epoch_kls.append(kl.item())
            loss = torch.stack(losses).mean()
            if not torch.isfinite(loss): raise FloatingPointError('Nonfinite PPO loss')
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), .5); optimizer.step()
            metrics.extend(batch_values)
        if not critic_only and np.mean(epoch_kls) > c['target_kl']: break
    result = dict(zip(('policy_loss', 'value_loss', 'entropy', 'approx_kl', 'geometry_penalty'), np.mean(metrics, axis=0).tolist()))
    result['explained_variance'] = float(1 - np.var(returns-roll['value']) / max(1e-8, np.var(returns)))
    return result


def train_phase(c, spec, source, root, signature, baseline, log):
    out = Path(root) / spec['name']; out.mkdir(parents=True, exist_ok=True)
    random.seed(spec['seed']); np.random.seed(spec['seed']); torch.manual_seed(spec['seed'])
    torch.set_num_threads(c['torch_threads'])
    model, _ = load_model(source)
    optimizer = torch.optim.Adam(model.parameters(), lr=c['learning_rate'])
    steps = 0; updates = 0; counts = None; best = None; stale = 0
    family_decisions = Counter()
    best_path = out / 'best.pt'; last = out / 'last.pt'
    if last.exists():
        model, state = load_model(last)
        if state['fingerprint'] != signature: raise ValueError('Resume source/config mismatch')
        optimizer = torch.optim.Adam(model.parameters(), lr=c['learning_rate'])
        optimizer.load_state_dict(state['optimizer']); steps = state['steps']; counts = state['counts']; updates = state['updates']
        torch.set_rng_state(state['torch_rng']); np.random.set_state(state['numpy_rng']); random.setstate(state['python_rng'])
        best = state['best']; stale = state['stale']
        family_decisions.update(state.get('family_decisions', {}))
    elif not (out / 'initial.pt').exists():
        save(out / 'initial.pt', model, c, signature, steps=0, source=str(source))
    if (out / 'complete.json').exists():
        return json.loads((out / 'complete.json').read_text())
    tmp_env = Env(c); guard = tmp_env.guard; tmp_env.close()
    phase_index = [p['name'] for p in c['phases']].index(spec['name'])
    pool = Parallel(c, spec['phase'], phase_index * 100000, counts)
    rows = pool.initial; b = c['workers']; hidden = torch.zeros(b, c['hidden'])
    counts = [r['episode_count'] if 'episode_count' in r else (counts[i] if counts else 0) + 1 for i, r in enumerate(rows)]
    next_validation = (steps // c['validate_every'] + 1) * c['validate_every']
    def checkpoint(path):
        save(path, model, c, signature, steps=steps, optimizer=optimizer.state_dict(), counts=counts, updates=updates,
             best=best, stale=stale, phase=spec, source=str(source),
             family_decisions=dict(family_decisions),
             torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate())
    def event(**kwargs):
        row = dict(time=time.time(), phase=spec['name'], steps=steps, total_steps=spec['steps'], **kwargs)
        with (out / 'train.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        write(out / 'progress.json', row); log(**row)
    try:
        event(status='training_started', workers=b, resumed=last.exists())
        while steps < spec['steps']:
            if (Path(root) / 'PAUSE').exists():
                checkpoint(last); event(status='paused'); return dict(status='paused')
            roll = {k: [] for k in ('obs', 'privileged', 'hidden', 'start', 'latent', 'logp', 'value', 'reward', 'done', 'active')}
            episodes = []; started = time.monotonic()
            # Remaining budget is rounded by at most one worker batch, not a full rollout.
            n = min(c['rollout'], int(np.ceil((spec['steps'] - steps) / b)))
            for _ in range(n):
                obs, priv = stack(rows, 'obs'), stack(rows, 'privileged')
                starts = np.asarray([r['rnn_reset'] for r in rows], np.float32)
                with torch.no_grad():
                    dist, value, nh = model(torch.from_numpy(obs)[None], hidden, torch.from_numpy(priv)[None], torch.from_numpy(starts)[None])
                    latent = dist.sample()[0]; lp = dist.log_prob(latent[None])[0]
                following = pool.step(decode(latent.numpy(), obs))
                family_decisions.update(r['action_family'] for r in following)
                rewards = np.asarray([r['reward'] for r in following], np.float32)
                for j, r in enumerate(following):
                    if r['truncated']:
                        with torch.no_grad():
                            _, terminal_v, _ = model(torch.from_numpy(r['terminal_obs'])[None, None], nh[j:j+1],
                                torch.from_numpy(r['terminal_privileged'])[None, None], torch.tensor([[float(r['terminal_reset'])]]))
                        rewards[j] += c['gamma'] * terminal_v.item()
                    if 'episode' in r:
                        episodes.append(r['episode'])
                        with (out / 'episodes.jsonl').open('a') as f: f.write(json.dumps(r['episode'], allow_nan=False) + '\n')
                done = np.asarray([r['done'] for r in following], np.float32)
                active = np.asarray([r['decision_active'] for r in following], np.float32)
                data = dict(obs=obs, privileged=priv, hidden=hidden.numpy(), start=starts, latent=latent.numpy(),
                            logp=lp.numpy(), value=value[0].numpy(), reward=rewards, done=done, active=active)
                for k, v in data.items(): roll[k].append(v)
                hidden = nh.detach(); rows = following; steps += b
                counts = [r['episode_count'] for r in rows]
            roll = {k: np.stack(v) for k, v in roll.items()}
            with torch.no_grad():
                _, value, _ = model(torch.from_numpy(stack(rows, 'obs'))[None], hidden, torch.from_numpy(stack(rows, 'privileged'))[None],
                                    torch.tensor([[float(r['rnn_reset']) for r in rows]]))
            # New reward distribution: fit critic for two updates before actor changes.
            metrics = optimize(model, optimizer, c, roll, value[0].numpy(), guard, critic_only=updates < 2)
            updates += 1; checkpoint(last)
            keys = ('damage_dealt', 'deaths', 'enemy_control_fraction', 'raw_invalid', 'unresolved', 'recovery_success_rate')
            means = {k: float(np.mean([r[k] for r in episodes if r.get(k) is not None])) for k in keys if any(r.get(k) is not None for r in episodes)}
            event(status='training', updates=updates, episodes=len(episodes), seconds=time.monotonic()-started,
                  decisions_per_s=b*n/max(.01, time.monotonic()-started), episode_means=means,
                  decision_shares={k:v/max(1,steps) for k,v in family_decisions.items()},
                  families={k: sum(e['family'] == k for e in episodes) for k in ('defense', 'supply', 'multi', 'chase', 'full')}, **metrics)
            if steps >= next_validation or steps >= spec['steps']:
                snapshot = out / f'step-{steps}.pt'; checkpoint(snapshot)
                # Release worker RAM before evaluation. A rollout cut already
                # bootstraps correctly; unfinished worlds are not counted as
                # completed episodes and restart with new seeds afterwards.
                pool.close(); pool = None
                event(status='development_check')
                report = evaluate(c, {'candidate': str(snapshot)}, 'dev_short', out / 'checks' / str(steps), signature)
                decision = selection(report['candidate'], baseline, c)
                if steps >= c['full_validate_every'] and (next_validation % c['full_validate_every'] == 0 or steps >= spec['steps']):
                    full = evaluate(c, {'candidate': str(snapshot)}, 'dev_full', out / 'checks_full' / str(steps), signature)
                    decision['full'] = full['candidate']['full']
                    # Full-game behavior participates in selection, not just diagnostics.
                    original = json.loads((Path(root) / 'baseline_full/summary.json').read_text())['original']['full']
                    candidate_full = full['candidate']['full']
                    decision['score'] += 2. * (original['enemy_control_fraction'] - candidate_full['enemy_control_fraction'])
                    decision['score'] += .1 * float(np.log((candidate_full['damage_dealt_per_alive_min'] + 1) / (original['damage_dealt_per_alive_min'] + 1)))
                    decision['score'] -= .1 * (candidate_full['deaths'] * 60 / max(1, candidate_full['duration_s']) - original['deaths'] * 60 / max(1, original['duration_s']))
                    decision['eligible'] = bool(decision['eligible'] and candidate_full['effective_invalid'] == 0 and
                        candidate_full['unresolved'] <= max(.05, original['unresolved'] + c['selection']['unresolved_allowance']))
                    decision['full_verified'] = True
                improved = decision['eligible'] and (best is None or decision['score'] > best['score'] + c['selection']['min_improvement'])
                # Compare like-with-like: a full-checked candidate replaces a short-only
                # candidate, but a short-only check cannot replace a full-checked one.
                if best and best.get('full_verified') and not decision.get('full_verified'): improved = False
                if decision.get('full_verified') and decision['eligible'] and (best is None or not best.get('full_verified')): improved = True
                if improved:
                    best = dict(decision, steps=steps); stale = 0
                    checkpoint(best_path)
                else: stale += 1
                write(out / 'checks' / str(steps) / 'selection.json', decision)
                checkpoint(last); event(status='development_complete', decision=decision, best=best, stale=stale)
                next_validation = (steps // c['validate_every'] + 1) * c['validate_every']
                if stale >= c['patience'] and steps >= c['selection']['patience_min_steps']:
                    event(status='early_stop', reason='Three development checks without improvement'); break
                if steps < spec['steps']:
                    pool = Parallel(c, spec['phase'], phase_index * 100000, counts)
                    rows = pool.initial; hidden.zero_(); counts = [x + 1 for x in counts]
        if best is None:
            result = dict(status='needs_analysis', phase=spec['name'], steps=steps, reason='No checkpoint passed the predeclared execution/combat gates')
        else:
            result = dict(status='complete', phase=spec['name'], steps=steps, checkpoint=str(best_path), selection=best)
        write(out / 'complete.json', result); return result
    finally:
        if pool is not None: pool.close()
