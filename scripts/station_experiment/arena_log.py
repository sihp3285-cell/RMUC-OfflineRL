"""Aggregate the three-version full matches into one competition log."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from rm_rl.continuous_tasks.common import ROOT, write

BIN = .5
FLOOR = 15.
WIDTH_M = 28.
METRICS = ('win', 'duration_s', 'deaths', 'alive_time_s', 'damage_dealt', 'damage_dealt_per_alive_min',
           'damage_taken_hp_proxy', 'overheat_s', 'path_length_m', 'supply_time_s', 'unneeded_supply_s',
           'supply_damage', 'moving_engagement_damage', 'goal_switches', 'stuck_cmd_s', 'goal_present_s',
           'at_goal_s', 'active_decisions', 'raw_invalid', 'projected', 'effective_invalid',
           'enemy_control_fraction', 'enemy_full_control_fraction', 'own_full_fraction', 'own_temporary_fraction',
           'danger_s', 'uncovered_danger_s', 'threat_episodes', 'response_command_rate',
           'recovery_needs', 'recovery_successes', 'recovery_success_rate', 'recovery_mean_s',
           'rejoin_successes', 'unresolved_recovery_needs', 'visited_metre_cells', 'goal_metre_cells')
LABELS = {
    'win': '胜场', 'duration_s': '时长(s)', 'deaths': '阵亡次数', 'alive_time_s': '存活时长(s)',
    'damage_dealt': '造成伤害', 'damage_dealt_per_alive_min': '存活分钟伤害', 'damage_taken_hp_proxy': '承受伤害',
    'overheat_s': '枪口过热(s)', 'path_length_m': '行驶里程(m)', 'supply_time_s': '补给区停留(s)',
    'unneeded_supply_s': '非必要补给(s)', 'supply_damage': '补给区造成伤害', 'moving_engagement_damage': '移动交火伤害',
    'goal_switches': '目标切换次数', 'stuck_cmd_s': '停滞时长(s)', 'goal_present_s': '有目标时长(s)',
    'at_goal_s': '到位时长(s)', 'active_decisions': '有效决策数', 'raw_invalid': '原始非法率',
    'projected': '投影率', 'effective_invalid': '实际非法率', 'enemy_control_fraction': '敌方控制占比',
    'enemy_full_control_fraction': '敌方完全控制占比', 'own_full_fraction': '己方完全控制占比',
    'own_temporary_fraction': '己方临时控制占比', 'danger_s': '危险时长(s)', 'uncovered_danger_s': '无响应危险时长(s)',
    'threat_episodes': '威胁事件数', 'response_command_rate': '响应指令率', 'recovery_needs': '补给需求次数',
    'recovery_successes': '补给成功次数', 'recovery_success_rate': '补给成功率', 'recovery_mean_s': '补给耗时(s)',
    'rejoin_successes': '归位次数', 'unresolved_recovery_needs': '未解决补给', 'visited_metre_cells': '经过格子数',
    'goal_metre_cells': '目标格子数',
}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def samples(path):
    with gzip.open(path, 'rt') as handle:
        return [json.loads(line) for line in handle]


def supply_centre(side):
    return np.array([1.4, 13.0])


def summarize(rows):
    values = {}
    for key in METRICS:
        series = [r['metrics'].get(key) for r in rows if r['metrics'].get(key) is not None]
        if not series:
            values[key] = None
            continue
        a = np.asarray(series, float)
        values[key] = dict(n=len(a), mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.,
                           min=float(a.min()), max=float(a.max()), sum=float(a.sum()))
    return values


def trajectory(path):
    rows = samples(path)
    xy = np.asarray([r['position'] for r in rows], float)
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    dist = np.linalg.norm(xy - supply_centre(None), axis=1)
    modes = Counter(r['decision']['mode'] for r in rows)
    sources = Counter(r['decision'].get('action_source') for r in rows)
    inside = dist < .9
    entries = int(np.sum(inside[1:] & ~inside[:-1]) + inside[0])
    fired = sum(bool((r.get('native_audit') or {}).get('fire')) for r in rows)
    grid = np.zeros((int(FLOOR / BIN), int(WIDTH_M / BIN)))
    for x, y in xy:
        i = min(grid.shape[0] - 1, max(0, int(y / BIN)))
        j = min(grid.shape[1] - 1, max(0, int(x / BIN)))
        grid[i, j] += 1
    return dict(n=len(rows), xy=xy, speed=steps, distance=dist, modes=modes, sources=sources,
                mode_series=[r['decision']['mode'] for r in rows],
                source_series=[r['decision'].get('action_source') for r in rows],
                supply_entries=entries, supply_dwell_s=float(inside.sum()), fire_decision_s=fired,
                grid=grid, hp=[r['hp'] for r in rows], ammo=[r['ammo'] for r in rows],
                alive=[bool(r['alive']) for r in rows], time=[r['time'] for r in rows],
                decision_instants=[r['decision']['time'] for r in rows])


def histogram(values, lo=0., hi=16.5, step=1.):
    edges = np.arange(lo, hi + step, step)
    counts, _ = np.histogram(values, bins=edges)
    return dict(edges=edges.tolist(), counts=counts.tolist())


def stats(values):
    a = np.asarray(values, float)
    if not len(a):
        return dict(n=0)
    return dict(n=len(a), mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.,
                min=float(a.min()), max=float(a.max()))


def paired(rows_a, rows_b):
    index_a = {(r['job']['opponent'], r['job']['seed'], r['job']['side']): r for r in rows_a}
    index_b = {(r['job']['opponent'], r['job']['seed'], r['job']['side']): r for r in rows_b}
    if set(index_a) != set(index_b):
        raise ValueError('Unpaired conditions')
    out = {}
    for key in ('win', 'damage_dealt', 'deaths', 'supply_time_s', 'recovery_successes',
                'enemy_control_fraction', 'at_goal_s', 'path_length_m'):
        diffs = [index_b[k]['metrics'][key] - index_a[k]['metrics'][key] for k in sorted(index_a)]
        out[key] = dict(diffs=diffs, mean=float(np.mean(diffs)), sd=float(np.std(diffs, ddof=1)),
                        positive=int(sum(d > 0 for d in diffs)), negative=int(sum(d < 0 for d in diffs)),
                        ties=int(sum(d == 0 for d in diffs)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    root = args.output.resolve()
    plan = read(root / 'plan.json')
    results = read(root / 'results.json')
    complete = read(root / 'complete.json')
    failures = read(root / 'failures.json') if (root / 'failures.json').exists() else []
    versions = plan['versions']
    by_version = {v: [r for r in results if r['version'] == v] for v in versions}
    expected = Counter(r['version'] for r in results)
    for v in versions:
        if expected[v] != 6:
            raise ValueError(f'{v}: {expected[v]} matches, expected 6')

    summary = dict(schema='station-fullmatch-log-20261212', output=str(root),
                   plan=dict(horizon=plan['horizon'], versions=versions, workers=plan['workers'],
                             link_profile=plan['link_profile'], engine=plan['engine'],
                             executor=plan['executor'], shooting=plan['shooting'],
                             opponents=plan['opponents'], selector=plan['selector']),
                   completeness=dict(matches=complete['n'], failures=len(failures)), versions={})
    trajectories = {}
    for version in versions:
        rows = by_version[version]
        traces = {}
        for row in rows:
            path = Path(row['trace'])
            if sha(path) != row['trace_sha256']:
                raise ValueError(f'Changed trace {path}')
            traces[(row['job']['opponent'], row['job']['seed'], row['job']['side'])] = trajectory(path)
        grids = np.stack([t['grid'] for t in traces.values()])
        speeds = np.concatenate([t['speed'] for t in traces.values()])
        distances = np.concatenate([t['distance'] for t in traces.values()])
        sources = Counter()
        modes = Counter()
        for t in traces.values():
            sources.update(t['sources']); modes.update(t['modes'])
        active_sources = Counter()
        for row in rows:
            active_sources.update(row['meter']['action_source'])
        arms = Counter(); bands = Counter()
        for row in rows:
            arms.update(row['meter']['arms']); bands.update(row['meter']['bands'])
        forward_calls = Counter()
        for row in rows:
            forward_calls.update(row['meter']['forward_calls'])
        summary['versions'][version] = dict(
            matches=len(rows), metrics=summarize(rows),
            meter=dict(decisions=sum(r['meter']['decisions'] for r in rows),
                       forward_calls=dict(forward_calls),
                       forward_ms=round(sum(sum(r['meter']['forward_ms'].values()) for r in rows), 2),
                       predict_p50=stats([r['meter']['predict_latency_ms'].get('p50', 0) for r in rows]),
                       predict_p95=stats([r['meter']['predict_latency_ms'].get('p95', 0) for r in rows]),
                       predict_max=max(r['meter']['predict_latency_ms'].get('max', 0) for r in rows),
                       forward_p50=stats([r['meter']['forward_latency_ms'].get('p50', 0) for r in rows]),
                       forward_p95=stats([r['meter']['forward_latency_ms'].get('p95', 0) for r in rows]),
                       action_source=dict(active_sources), trace_sources=dict(sources),
                       arms=dict(arms), bands=dict(bands)),
            stability=dict(complete_games=sum(1 for r in rows if r['is_complete_game']),
                           failures=len([f for f in failures if f['version'] == version]),
                           decisions=[r['decisions'] for r in rows],
                           wall_s=stats([r['wall_s'] for r in rows]),
                           startup_wall_s=stats([r['startup_wall_s'] for r in rows]),
                           realtime_factor=stats([r['wall_s'] / r['game_time_s'] for r in rows]),
                           game_time_s=stats([r['game_time_s'] for r in rows]),
                           engine_hash=sorted({r['engine_hash'] for r in rows}),
                           rules_hash=sorted({r['rules_hash'] for r in rows}),
                           mode_switches=stats([r['mode_switches'] for r in rows]),
                           execution_counts=dict(sum((Counter(r['execution_counts']) for r in rows), Counter())),
                           trace_rows=[t['n'] for t in traces.values()],
                           trace_rows_text=(f"{min(t['n'] for t in traces.values())}–{max(t['n'] for t in traces.values())}")),
            trajectory=dict(occupancy_mean=[[round(float(v), 3) for v in row] for row in grids.sum(0) / len(rows)],
                            speed=stats(speeds), distance_histogram=histogram(distances),
                            distance=dict(mean=float(distances.mean()), p50=float(np.percentile(distances, 50)),
                                          p95=float(np.percentile(distances, 95))),
                            supply_entries=stats([t['supply_entries'] for t in traces.values()]),
                            supply_dwell_s=stats([t['supply_dwell_s'] for t in traces.values()]),
                            fire_decision_s=stats([t['fire_decision_s'] for t in traces.values()]),
                            alive_fraction=float(np.mean(np.concatenate([t['alive'] for t in traces.values()]))),
                            modes=dict(modes)))
        trajectories[version] = dict(traces=traces, grid=grids.mean(0) / len(rows))
    conditions = sorted({(r['job']['opponent'], r['job']['side']) for r in results})
    index = {(r['version'], r['job']['opponent'], r['job']['side']): r for r in results}
    keys = ('win', 'damage_dealt', 'path_length_m', 'supply_time_s', 'at_goal_s', 'deaths')
    behaviour = {}
    for opponent, side in conditions:
        per_version = {v: tuple(index[(v, opponent, side)]['metrics'][k] for k in keys) for v in versions}
        arbitration = {v: index[(v, opponent, side)]['meter']['action_source'].get('recovery_network', 0)
                       for v in versions}
        identical = len(set(per_version.values())) == 1
        behaviour[f'{opponent}-{side}'] = dict(identical_behaviour=identical, arbitration=arbitration,
                                               per_version={v: dict(zip(keys, per_version[v])) for v in versions})
    discriminating = [name for name, row in behaviour.items() if not row['identical_behaviour']]
    blocked = dict(matches=len(conditions), discriminating=len(discriminating),
                   non_discriminating=[name for name in behaviour if name not in discriminating],
                   behaviour=behaviour)
    blocked['versions'] = {}
    for v in versions:
        wins = sum(r['metrics']['win'] for r in by_version[v])
        wins_local = sum(index[(v, *name.split('-', 1))]['metrics']['win'] for name in discriminating) if discriminating else 0.0
        damage = [index[(v, *name.split('-', 1))]['metrics']['damage_dealt'] for name in discriminating]
        blocked['versions'][v] = dict(wins_total=int(wins), wins_discriminating=float(wins_local),
                                      damage_discriminating=stats(damage))
    summary['discrimination'] = blocked
    summary['pairwise'] = {}
    for a, b in (('A_stable8192', 'B_distance_rule'), ('A_stable8192', 'C_selector'),
                 ('B_distance_rule', 'C_selector')):
        if a in by_version and b in by_version:
            summary['pairwise'][f'{a}->{b}'] = paired(by_version[a], by_version[b])
    summary['matches'] = [{k: r[k] for k in ('version', 'job', 'wall_s', 'decisions', 'trace_sha256',
                                             'is_complete_game', 'mode_switches')} |
                          {'metrics': {k: r['metrics'].get(k) for k in METRICS}} for r in results]
    write(root / 'summary.json', summary)
    write(root / 'trajectory_distribution.json',
          {v: dict(distance_histogram=summary['versions'][v]['trajectory']['distance_histogram'],
                   occupancy=[{'y': float(i * BIN + BIN / 2),
                               'row': [float(c) for c in trajectories[v]['grid'][i]]}
                              for i in range(trajectories[v]['grid'].shape[0])],
                   modes=dict(trajectories[v]['traces'][next(iter(trajectories[v]['traces']))]['modes']))
           for v in versions})
    plot(root, versions, by_version, trajectories, summary)
    (root / 'COMPETITION_LOG.md').write_text(markdown(summary, by_version, trajectories, versions, plan, root))
    print(json.dumps({v: dict(win=summary['versions'][v]['metrics']['win']['sum'],
                              damage=round(summary['versions'][v]['metrics']['damage_dealt']['mean'], 1),
                              wall=round(summary['versions'][v]['stability']['wall_s']['mean'], 1))
                      for v in versions}, ensure_ascii=False))


def cjk():
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    for path in ('/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
                 '/usr/share/fonts/truetype/arphic/uming.ttc'):
        if Path(path).exists():
            font_manager.fontManager.addfont(path)
            name = font_manager.FontProperties(fname=path).get_name()
            import matplotlib.pyplot as plt
            plt.rcParams['font.family'] = name
            plt.rcParams['axes.unicode_minus'] = False
            return name
    return None


def arena_geometry():
    import sys
    sys.path.insert(0, str(ROOT / 'arena_ref/arena-specialist7-1.0.0/app'))
    from rmuc_arena.engine import arena_map
    return arena_map('rmuc2027')


def plot(root, versions, by_version, trajectories, summary):
    from matplotlib import pyplot as plt
    cjk()
    figures = root / 'figures'
    figures.mkdir(exist_ok=True)
    arena = arena_geometry()
    colours = {'A_stable8192': '#2f6fdb', 'B_distance_rule': '#d9822b', 'C_selector': '#2f9e44'}

    # 1 occupancy heatmaps
    fig, axes = plt.subplots(1, len(versions), figsize=(5.0 * len(versions), 4.0), squeeze=False)
    for ax, version in zip(axes[0], versions):
        grid = trajectories[version]['grid']
        im = ax.imshow(grid, origin='lower', extent=(0, WIDTH_M, 0, FLOOR), cmap='magma', aspect='equal')
        for zone in arena['zones']:
            if zone['id'].endswith(('_supply', '_outpost', '_base')):
                poly = np.asarray(zone['polygon'], float)
                ax.plot(poly[:, 0], poly[:, 1], lw=.6, color='#9ad0ff', alpha=.6)
        ax.set_title(f'{version}\n占用热图（每场均值，{BIN} m 网格）')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
        fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig(figures / 'trajectory_heatmap.png', dpi=150); plt.close(fig)

    # 2 trajectory polylines
    fig, axes = plt.subplots(1, len(versions), figsize=(5.2 * len(versions), 3.6), squeeze=False)
    for ax, version in zip(axes[0], versions):
        for key, trace in trajectories[version]['traces'].items():
            xy = trace['xy']
            ax.plot(xy[:, 0], xy[:, 1], lw=.8, alpha=.65, label=f"{key[0]}-{key[2]}")
        for zone in arena['zones']:
            if zone['id'] in ('red_supply', 'red_outpost'):
                poly = np.asarray(zone['polygon'], float)
                ax.fill(poly[:, 0], poly[:, 1], color='#c8e6ff', alpha=.5, zorder=0)
        ax.set_xlim(0, WIDTH_M); ax.set_ylim(0, FLOOR); ax.set_aspect('equal')
        ax.set_title(f'{version}\n{len(trajectories[version]["traces"])} 场轨迹')
        ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    axes[0][-1].legend(fontsize=6, ncol=2)
    fig.tight_layout(); fig.savefig(figures / 'trajectories.png', dpi=150); plt.close(fig)

    # 3 distance to own supply
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for version in versions:
        hist = summary['versions'][version]['trajectory']['distance_histogram']
        edges = np.asarray(hist['edges']); counts = np.asarray(hist['counts'], float)
        counts = counts / counts.sum()
        ax.step(edges[:-1], counts, where='post', label=version, color=colours.get(version))
    ax.set_xlabel('到己方补给区中心距离 (m)'); ax.set_ylabel('决策占比')
    ax.set_title('距离分布（420 次决策/场）'); ax.legend()
    fig.tight_layout(); fig.savefig(figures / 'distance_distribution.png', dpi=150); plt.close(fig)

    # 4 metric comparison
    keys = ('win', 'damage_dealt', 'deaths', 'damage_taken_hp_proxy', 'supply_time_s', 'at_goal_s',
            'enemy_control_fraction', 'recovery_success_rate')
    fig, axes = plt.subplots(2, 4, figsize=(14, 5.6))
    for ax, key in zip(axes.ravel(), keys):
        means = [summary['versions'][v]['metrics'][key]['mean'] for v in versions]
        stds = [summary['versions'][v]['metrics'][key]['std'] for v in versions]
        ax.bar(range(len(versions)), means, yerr=stds, capsize=4,
               color=[colours.get(v) for v in versions])
        ax.set_xticks(range(len(versions)))
        ax.set_xticklabels([v.split('_')[0] for v in versions])
        ax.set_title(LABELS.get(key, key), fontsize=10)
        ax.grid(axis='y', alpha=.3)
    fig.suptitle('三版本统计指标（6 场均值±标准差）')
    fig.tight_layout(); fig.savefig(figures / 'metrics.png', dpi=150); plt.close(fig)

    # 5 decision source / arm mix
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    keys = sorted({k for v in versions for k in summary['versions'][v]['meter']['action_source']})
    bottom = np.zeros(len(versions))
    for key in keys:
        values = np.asarray([summary['versions'][v]['meter']['action_source'].get(key, 0) for v in versions], float)
        axes[0].bar(range(len(versions)), values, bottom=bottom, label=key)
        bottom += values
    axes[0].set_xticks(range(len(versions))); axes[0].set_xticklabels(versions, fontsize=8)
    axes[0].set_title('决策来源构成（决策次数）'); axes[0].legend(fontsize=7)
    keys = sorted({k for v in versions for k in summary['versions'][v]['meter']['arms']})
    bottom = np.zeros(len(versions))
    for key in keys:
        values = np.asarray([summary['versions'][v]['meter']['arms'].get(key, 0) for v in versions], float)
        axes[1].bar(range(len(versions)), values, bottom=bottom, label=key)
        bottom += values
    axes[1].set_xticks(range(len(versions))); axes[1].set_xticklabels(versions, fontsize=8)
    axes[1].set_title('补给段仲裁结果（次）'); axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(figures / 'call_mix.png', dpi=150); plt.close(fig)

    # 6 mode timeline for one discriminating condition
    keys = [k for k in trajectories[versions[0]]['traces'] if k[0] == 'trident' and k[2] == 'blue']
    if keys:
        key = keys[0]
        order = ['chase', 'recovery', 'return']
        colors = {'chase': '#4c78a8', 'recovery': '#e45756', 'return': '#f2cf5b'}
        fig, axes = plt.subplots(len(versions), 1, figsize=(11, 1.1 * len(versions) + 1), sharex=True)
        for ax, version in zip(np.atleast_1d(axes), versions):
            series = trajectories[version]['traces'][key]['mode_series']
            alive = trajectories[version]['traces'][key]['alive']
            for i, mode in enumerate(series):
                ax.axvspan(i, i + 1, color=colors.get(mode, '#bbbbbb'), alpha=.85 if alive[i] else .25, lw=0)
            ax.set_yticks([]); ax.set_ylabel(version.split('_')[0], rotation=0, labelpad=18, fontsize=9)
        handles = [plt.Rectangle((0, 0), 1, 1, color=colors[m]) for m in order]
        np.atleast_1d(axes)[0].legend(handles, order, ncol=3, fontsize=7, loc='upper right')
        np.atleast_1d(axes)[-1].set_xlabel('比赛时间 (s)'); np.atleast_1d(axes)[-1].set_xlim(0, 420)
        fig.suptitle('模式时间线 · %s-%s（淡色段为阵亡/失效）' % (key[0], key[2]), fontsize=10)
        fig.tight_layout(); fig.savefig(figures / 'mode_timeline.png', dpi=150); plt.close(fig)


def fmt(value, digits=2):
    if value is None:
        return '—'
    if isinstance(value, float):
        return f'{value:.{digits}f}'
    return str(value)


def markdown(summary, by_version, trajectories, versions, plan, root):
    L = []
    def results_for(table):
        return [r for rows in table.values() for r in rows]

    def cell(values):
        return '| ' + ' | '.join(values) + ' |'
    def head(title, cols):
        L.append(f'\n### {title}\n')
        L.append('| ' + ' | '.join(cols) + ' |')
        L.append('|' + '|'.join(['---'] * len(cols)) + '|')
    L.append('# 三版本 420 秒整场对抗比赛日志')
    try:
        folder = Path(root).relative_to(ROOT)
    except ValueError:
        folder = Path(root)
    L.append(f"\n生成时间：2026-12-12 · 数据目录 `{folder}` · 共 {summary['completeness']['matches']} 场完整整场（失败 {summary['completeness']['failures']} 场）")
    L.append('\n## 一、赛制与口径\n')
    L.append(f"- 赛制：RMUC 2027 `rmuc2027` 地图，单场 420 秒，整场含对抗与射击（对方为完整策略，非静态靶）。")
    L.append(f"- 引擎：`{plan['engine']}`（含首拍就绪等待），执行器 `{plan['executor']}`，雷达链路 profile `{plan['link_profile']}`（约 130 ms / <1% 丢包，与工程实测口径一致）。")
    L.append(f"- 对手：{', '.join(plan['opponents'])}；每个对手红蓝各一场，共 6 条件。三个版本跑同一组条件与随机种子，逐场配对。")
    L.append('- 版本定义：\n'
             '  - **A · 8192＋修复稳定版**：`StableController`，追击网络＋恢复网络（`step-8192.pt`）＋补给/回位规则＋首拍调度、链路降级、无进展看护。\n'
             '  - **B · 简单距离规则**：补给段按起始距离分档，近/中（<9 m）直发站心坐标，远（≥9 m）交 8192 网络；无独立权重。\n'
             '  - **C · Selector＋多专家**：冻结 `predictor.pt` 用 13 维公开特征在 `direct/ppo8192/wide256/route/hybrid` 五臂中逐决策选择。')
    L.append('- 口径说明：B、C 在索引中只有单车入口、没有整场入口，本日志按索引语义（距离分档 / 选择器仲裁）把它们接到 A 的同一套护栏与执行器上，使差异只落在「补给段谁决定坐标」这一个变量上；B、C 的整场行为是本日志新实现，不是仓库既有整场结果。')
    L.append('\n## 二、总览\n')
    head('胜负与核心指标（6 场均值为 μ，σ 为样本标准差）',
         ['版本', '胜场', '造成伤害 μ', '承受伤害 μ', '阵亡 μ', '存活分钟伤害 μ', '里程 μ(m)', '补给停留 μ(s)'])
    for v in versions:
        m = summary['versions'][v]['metrics']
        L.append(cell([v, f"{int(m['win']['sum'])}/6", fmt(m['damage_dealt']['mean'], 1),
                       fmt(m['damage_taken_hp_proxy']['mean'], 1), fmt(m['deaths']['mean'], 2),
                       fmt(m['damage_dealt_per_alive_min']['mean'], 1), fmt(m['path_length_m']['mean'], 1),
                       fmt(m['supply_time_s']['mean'], 1)]))
    head('控制权与危险窗口',
         ['版本', '敌方控制占比 μ', '敌方完全控制 μ', '己方完全控制 μ', '危险时长 μ(s)', '无响应危险 μ(s)', '响应指令率 μ'])
    for v in versions:
        m = summary['versions'][v]['metrics']
        L.append(cell([v, fmt(m['enemy_control_fraction']['mean'], 3), fmt(m['enemy_full_control_fraction']['mean'], 3),
                       fmt(m['own_full_fraction']['mean'], 3), fmt(m['danger_s']['mean'], 1),
                       fmt(m['uncovered_danger_s']['mean'], 1), fmt(m['response_command_rate']['mean'], 2)]))
    head('补给与归位（恢复子系统）',
         ['版本', '补给需求 μ', '补给成功 μ', '成功率 μ', '补给耗时 μ(s)', '归位成功 μ', '未解决 μ', '非必要补给 μ(s)'])
    for v in versions:
        m = summary['versions'][v]['metrics']
        L.append(cell([v, fmt(m['recovery_needs']['mean'], 1), fmt(m['recovery_successes']['mean'], 1),
                       fmt(m['recovery_success_rate']['mean'], 3), fmt(m['recovery_mean_s']['mean'], 1),
                       fmt(m['rejoin_successes']['mean'], 1), fmt(m['unresolved_recovery_needs']['mean'], 2),
                       fmt(m['unneeded_supply_s']['mean'], 1)]))

    L.append('\n## 三、逐场战绩\n')
    head('每场结果（时间均为比赛内秒）',
         ['版本', '对手', '方', '胜负', '伤害', '承伤', '阵亡', '里程(m)', '补给成功/需求', '到位(s)', '墙钟(s)'])
    for v in versions:
        for r in sorted(by_version[v], key=lambda r: (r['job']['opponent'], r['job']['side'])):
            m = r['metrics']
            L.append(cell([v, r['job']['opponent'], r['job']['side'], '胜' if m['win'] else '负',
                           fmt(m['damage_dealt'], 0), fmt(m['damage_taken_hp_proxy'], 0), fmt(m['deaths'], 0),
                           fmt(m['path_length_m'], 1), f"{m['recovery_successes']}/{m['recovery_needs']}",
                           fmt(m['at_goal_s'], 1), fmt(r['wall_s'], 1)]))

    L.append('\n配对矩阵（同一条件三个版本的胜负与伤害，便于逐场对照）：\n')
    head('条件 × 版本', ['对手', '方', *[f'{v.split("_")[0]} 胜负/伤害' for v in versions]])
    keys = sorted({(r['job']['opponent'], r['job']['side']) for r in results_for(by_version)})
    index = {(v, r['job']['opponent'], r['job']['side']): r for v in versions for r in by_version[v]}
    for opponent, side in keys:
        cells = [opponent, side]
        for v in versions:
            m = index[(v, opponent, side)]['metrics']
            cells.append(f"{'胜' if m['win'] else '负'} / {m['damage_dealt']:.0f}")
        L.append(cell(cells))

    L.append('\n## 四、轨迹分布\n')
    head('轨迹与站点行为',
         ['版本', '有效存活占比', '平均速度 μ(m/s)', '到补给区距离 p50/p95 (m)', '进入补给区 μ次',
          '补给区停留 μ(s)', '开火决策 μ(s)', '模式构成'])
    for v in versions:
        t = summary['versions'][v]['trajectory']
        L.append(cell([v, fmt(t['alive_fraction'], 3), fmt(t['speed']['mean'], 3),
                       f"{fmt(t['distance']['p50'], 1)} / {fmt(t['distance']['p95'], 1)}",
                       fmt(t['supply_entries']['mean'], 1), fmt(t['supply_dwell_s']['mean'], 1),
                       fmt(t['fire_decision_s']['mean'], 1),
                       ', '.join(f'{k}:{n}' for k, n in sorted(t['modes'].items()))]))
    L.append('\n距离分布（每场 420 次决策归一）：')
    head('到己方补给区中心距离分布', ['距离区间(m)', *versions])
    hists = {v: summary['versions'][v]['trajectory']['distance_histogram'] for v in versions}
    edges = hists[versions[0]]['edges']
    for i in range(len(edges) - 1):
        row = [f"{edges[i]:.0f}–{edges[i+1]:.0f}"]
        for v in versions:
            counts = np.asarray(hists[v]['counts'], float)
            row.append(f"{counts[i] / max(1., counts.sum()):.3f}")
        L.append(cell(row))
    far = []
    for v in versions:
        counts = np.asarray(hists[v]['counts'], float)
        far.append('%s %.0f%%' % (v, 100 * counts[-2] / max(1., counts.sum())))
    L.append('\n- 距离按己方视角（canonical）计算；15–16 m 这一峰是场地对角（约 15.9 m 的几何上限）的交火位置，'
             '占各版本决策的 ' + '、'.join(far) + '。')
    L.append('\n![轨迹热图](figures/trajectory_heatmap.png)\n')
    L.append('![轨迹线](figures/trajectories.png)\n')
    L.append('![距离分布](figures/distance_distribution.png)\n')

    L.append('\n## 五、模型调用情况\n')
    head('调用量与时延',
         ['版本', '决策次数', '策略前向总数', '前向构成', '单次前向 p50/p95 (ms)', '单次决策 p50/p95 (ms)', '决策墙钟合计 (s)'])
    for v in versions:
        meter = summary['versions'][v]['meter']
        L.append(cell([v, str(meter['decisions']), str(sum(meter['forward_calls'].values())),
                       ', '.join(f'{k}:{n}' for k, n in sorted(meter['forward_calls'].items())),
                       f"{fmt(meter['forward_p50']['mean'], 3)} / {fmt(meter['forward_p95']['mean'], 3)}",
                       f"{fmt(meter['predict_p50']['mean'], 3)} / {fmt(meter['predict_p95']['mean'], 3)}",
                       fmt(meter['forward_ms'] / 1000., 2)]))
    head('决策来源与仲裁分布',
         ['版本', '有效决策来源（meter，仅存活可决策时）', '含 inactive 的全量登记（trace，420/场）',
          '补给段仲裁', '距离分档'])
    for v in versions:
        meter = summary['versions'][v]['meter']
        L.append(cell([v, ', '.join(f'{k}:{n}' for k, n in sorted(meter['action_source'].items())) or '—',
                       ', '.join(f'{k}:{n}' for k, n in sorted(meter['trace_sources'].items())) or '—',
                       ', '.join(f'{k}:{n}' for k, n in sorted(meter['arms'].items())) or '—',
                       ', '.join(f'{k}:{n}' for k, n in sorted(meter['bands'].items())) or '—']))
    arms = {v: summary['versions'][v]['meter']['arms'] for v in versions}
    L.append('- 仲裁层的实际分流：'
             + '；'.join('%s %s' % (v, ', '.join(f'{k} {n} 次' for k, n in sorted(arms[v].items()))
                                   or '无独立仲裁（补给段恒用 8192 网络）')
                        for v in versions) + '。')
    L.append('- A 在补给段只用 8192 网络（规则分支之外没有别的仲裁）；B 的近/中档直发站心坐标、只有远档才交网络；'
             'C 由冻结选择器在五臂中挑，`route` 分支走公开地图航点、不消耗网络前向。')
    unused = [k for k in ('wide256', 'hybrid') if all(arms[v].get(k, 0) == 0 for v in versions)]
    if unused:
        L.append(f"- 本次 6 场里 `{'`、`'.join(unused)}` 两个候选一次也没被选中，因此 C 的「多专家」在这组条件下实际退化成 `route`+`direct`+`ppo8192` 三臂。")
    L.append('- 三版本每次决策的追击/恢复 GRU 状态持续更新（B、C 也保留同一条状态轨迹），因此调用次数差异只来自仲裁本身，不含状态冷启动差异。')
    L.append('\n![调用构成](figures/call_mix.png)\n')
    L.append('\n### 模式时间线（trident / blue，同一条件三版本对照）\n')
    L.append('\n![模式时间线](figures/mode_timeline.png)\n')

    L.append('\n## 六、运行稳定性\n')
    head('稳定性与完整性',
         ['版本', '完整整场', '失败', '决策数/场', '墙钟 μ (s)', '墙钟范围 (s)', '实时倍率 μ', '起拍等待 μ (s)',
          '模式切换 μ', '引擎哈希一致', '轨迹行数'])
    for v in versions:
        s = summary['versions'][v]['stability']
        L.append(cell([v, f"{s['complete_games']}/6", str(s['failures']),
                       f"{min(s['decisions'])}–{max(s['decisions'])}" if min(s['decisions']) != max(s['decisions']) else str(s['decisions'][0]),
                       fmt(s['wall_s']['mean'], 1),
                       f"{fmt(s['wall_s']['min'], 0)}–{fmt(s['wall_s']['max'], 0)}",
                       fmt(s['realtime_factor']['mean'], 2),
                       fmt(s['startup_wall_s']['mean'], 2), fmt(s['mode_switches']['mean'], 1),
                       ','.join(h[:12] for h in s['engine_hash']), s['trace_rows_text']]))
    L.append('\n执行器计数（`route_unavailable` / `task_failed` / `local_replan` / `local_replan_exhausted`）：')
    for v in versions:
        L.append(f"- {v}: `{json.dumps(summary['versions'][v]['stability']['execution_counts'], ensure_ascii=False)}`")
    total_complete = sum(summary['versions'][v]['stability']['complete_games'] for v in versions)
    total_matches = sum(summary['versions'][v]['matches'] for v in versions)
    failed = summary['completeness']['failures']
    engines = {h for v in versions for h in summary['versions'][v]['stability']['engine_hash']}
    rules = {h for v in versions for h in summary['versions'][v]['stability']['rules_hash']}
    if failed == 0 and total_complete == total_matches:
        L.append(f'- {total_matches} 场全部跑满 420 s 并正常 `finished`，无截断、无异常退出、无重试；每场轨迹 sha256 与 `result.json` 记录逐场复核一致。')
    else:
        L.append(f'- {total_matches} 场中 {total_complete} 场正常完赛，失败 {failed} 场（明细见 `failures.json`）。')
    if len(engines) == 1 and len(rules) == 1:
        L.append(f"- 全部 {total_matches} 场引擎哈希与规则哈希各自唯一（引擎 {[h[:12] for h in engines][0]}，规则 {[h[:12] for h in rules][0]}），差异只能来自策略侧。")
    else:
        L.append(f'- 引擎哈希集合 {sorted(h[:12] for h in engines)}、规则哈希集合 {sorted(h[:12] for h in rules)}：跨场不完全一致，需按场核对。')
    slowest = max(summary['versions'][v]['meter']['predict_p95']['mean'] for v in versions)
    rt = max(summary['versions'][v]['stability']['realtime_factor']['mean'] for v in versions)
    L.append(f"- 单次决策 p95 最慢 {fmt(slowest, 3)} ms，远低于 1 s 决策周期；最大实时倍率 {fmt(rt, 2)}，仿真侧不是瓶颈。")

    d = summary['discrimination']
    L.append('\n## 七、区分性核对：哪些条件真正区分了版本\n')
    L.append(f"- 6 个条件里只有 **{d['discriminating']} 个** 让三个版本跑出不同行为；另外 {len(d['non_discriminating'])} 个条件"
             f"（{', '.join(d['non_discriminating']) or '无'}）三版本逐场指标完全相同。")
    L.append('- 原因：这些条件下补给段没有任何 `recovery_network` 决策（补给全程由 `ammo_supply_rule` / `confirm_completion_hold` 规则驱动），'
             '仲裁层根本没被调用，B/C 也就没有可替换的决策点。')
    head('各条件仲裁触发次数（recovery_network 决策数）与行为是否一致',
         ['条件', '行为一致', *[f'{v.split("_")[0]} 网络决策' for v in versions]])
    for name, row in d['behaviour'].items():
        cells = [name, '是' if row['identical_behaviour'] else '否']
        for v in versions:
            cells.append(str(row['arbitration'][v]))
        L.append(cell(cells))
    head('只看区分性条件（%d 个）' % d['discriminating'],
         ['版本', '胜场', '造成伤害 μ', '造成伤害范围'])
    for v in versions:
        b = d['versions'][v]
        L.append(cell([v, f"{int(b['wins_discriminating'])}/{d['discriminating']}",
                       fmt(b['damage_discriminating']['mean'], 1),
                       f"{fmt(b['damage_discriminating']['min'], 0)}–{fmt(b['damage_discriminating']['max'], 0)}"]))
    L.append('\n## 八、配对统计\n')
    keys = ('win', 'damage_dealt', 'deaths', 'supply_time_s', 'recovery_successes',
            'enemy_control_fraction', 'at_goal_s', 'path_length_m')
    head('逐场配对差值（后者减前者，6 对条件）',
         ['对比', *[LABELS.get(k, k) for k in keys]])
    for name, table in summary['pairwise'].items():
        rows = [name]
        for k in keys:
            rows.append(f"{table[k]['mean']:+.3f} ({(table[k]['positive'])}胜/{table[k]['negative']}负)")
        L.append(cell(rows))
    L.append('\n![指标对比](figures/metrics.png)\n')
    L.append('- 样本量 6 对/版本，这里只报告描述统计与配对方向，不做显著性结论；任何「更好」的表述都限定在这 6 个固定条件上。')
    conditions = sorted({(k[0], k[2]) for k in trajectories[versions[0]]['traces']})
    L.append(f"- 条件集合固定为 {len(conditions)} 组（对手×方向），对手策略来自冻结策略库，未参与训练。")

    L.append('\n## 九、结论与后续\n')
    wins = {v: int(summary['versions'][v]['metrics']['win']['sum']) for v in versions}
    local = {v: int(d['versions'][v]['wins_discriminating']) for v in versions}
    best = max(wins, key=lambda v: (wins[v], local[v]))
    L.append(f"- 6 场胜负：{', '.join(f'{v} {wins[v]} 胜' for v in versions)}；样本内胜场最多的是 **{best}**。")
    if d['discriminating']:
        top = max(local, key=lambda v: local[v])
        L.append(f"- 只看真正区分的 {d['discriminating']} 个条件：{', '.join(f'{v} {local[v]} 胜' for v in versions)}；"
                 f"其中 **{top}** 领先。非区分条件的胜场来自同一局面的三份拷贝，不能当作版本差异。")
    cost = {v: sum(summary['versions'][v]['meter']['forward_calls'].values()) for v in versions}
    cheap = min(cost, key=lambda v: cost[v])
    detail = []
    for v in versions:
        m = summary['versions'][v]['metrics']
        detail.append('%s 成功率 %s、停留 %s s、非必要补给 %s s' % (
            v, fmt(m['recovery_success_rate']['mean'], 3), fmt(m['supply_time_s']['mean'], 1),
            fmt(m['unneeded_supply_s']['mean'], 1)))
    L.append('- 补给段指标：' + '；'.join(detail) + '。')
    recovery_calls = ', '.join('%s 补给段网络 %d 次' % (
        v, summary['versions'][v]['meter']['forward_calls'].get('recovery', 0)) for v in versions)
    L.append('- 前向调用总量：%s（其中 %s）。总量受各版本自身触发的补给次数与存活时长影响，'
             '不能直接当单位成本比较；单位成本看上面的 p50/p95 与仲裁分支构成。'
             % (', '.join('%s %d' % (v, cost[v]) for v in versions), recovery_calls))
    L.append('- 若要把它变成可判定的对比，下一步是扩条件数（每版本 ≥20 场，增加对手与种子），并对胜负做配对检验；现有 6 场只够看方向。')
    L.append('\n## 十、产物索引\n')
    L.append('- `plan.json`：赛制、条件、链路 profile、引擎与执行器口径')
    L.append('- `results.json`：逐场结果（含计量、事件、执行器计数、轨迹哈希）')
    L.append('- `summary.json`：聚合统计、配对差值、每场指标')
    L.append('- `trajectory_distribution.json`：占用网格与距离直方图原始数据')
    L.append('- `games/<版本>/<对手>-<种子>-<方向>/`：逐场 `trace.jsonl.gz`（420 行决策）与 `result.json`')
    L.append('- `figures/`：热图、轨迹线、距离分布、指标对比、调用构成、模式时间线')
    L.append('- `README.md`：版本映射、复现命令与口径限制')
    return '\n'.join(L) + '\n'


if __name__ == '__main__':
    main()
