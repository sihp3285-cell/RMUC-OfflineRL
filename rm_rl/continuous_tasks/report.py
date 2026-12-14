"""Condition-paired, colour-clustered comparison with explicit sample counts."""
import json
from pathlib import Path
import numpy as np
from .common import write

METRICS = ('enemy_control_fraction', 'own_full_fraction', 'damage_dealt', 'damage_dealt_per_alive_min',
           'deaths', 'alive_time_s', 'win', 'unresolved', 'raw_invalid', 'stuck_cmd_s',
           'recovery_success_rate', 'unneeded_supply_s', 'moving_engagement_damage')


def paired(rows, candidate='new', reference='original'):
    groups = {}
    for row in rows:
        key = json.dumps(row['job'], sort_keys=True)
        groups.setdefault(key, {})[row['policy']] = row
    common = [g for g in groups.values() if candidate in g and reference in g]
    result = dict(paired_conditions=len(common), metrics={})
    rng = np.random.default_rng(20261110)
    for metric in METRICS:
        clusters = {}
        values = []
        for group in common:
            a, b = group[candidate], group[reference]
            av, bv = a['metrics'].get(metric), b['metrics'].get(metric)
            if av is None or bv is None: continue
            job = a['job']; cluster = (job['family'], job['opponent'], job['seed'], job['teammate'])
            clusters.setdefault(cluster, []).append(av-bv); values.append((av, bv))
        if not values: continue
        # Red/blue from the same seed are a cluster, not independent matches.
        delta = np.asarray([np.mean(v) for v in clusters.values()])
        bootstrap = delta[rng.integers(len(delta), size=(4000, len(delta)))].mean(axis=1)
        result['metrics'][metric] = dict(n=len(values), clusters=len(delta), candidate=float(np.mean([x[0] for x in values])),
            reference=float(np.mean([x[1] for x in values])), difference=float(delta.mean()),
            interval95=[float(x) for x in np.percentile(bootstrap, [2.5, 97.5])])
    return result


def build(root):
    root = Path(root)
    full = json.loads((root/'test_full/results.json').read_text())
    short = json.loads((root/'test_short/results.json').read_text())
    report = dict(full={ref: paired(full, 'new', ref) for ref in ('original', 'v3')},
                  short={ref: paired(short, 'new', ref) for ref in ('original', 'v3')},
                  by_opponent={name: {ref: paired([r for r in full if r['job']['opponent']==name], 'new', ref)
                                      for ref in ('original', 'v3')} for name in sorted({r['job']['opponent'] for r in full})},
                  notes=['All final conditions are paired across all three policies.',
                         'Intervals resample paired scenario/seed clusters, with red/blue together; opponent-specific samples remain small.',
                         'This evaluates complete policy systems; V3 retains its task gate and hysteresis.',
                         'Simulator results do not establish hardware navigation, shooting, protocol transport or replenishment readiness.'])
    baseline=json.loads((root/'manifest.json').read_text())['config']['baseline']
    report['full_primary']={ref:paired([r for r in full if r['job']['teammate']==baseline],'new',ref) for ref in ('original','v3')}
    report['full_teammate_stress']={ref:paired([r for r in full if r['job']['teammate']!=baseline],'new',ref) for ref in ('original','v3')}
    report['by_family']={family:{ref:paired([r for r in short if r['job']['family']==family],'new',ref) for ref in ('original','v3')}
                         for family in ('defense','supply','multi','chase')}
    write(root/'comparison.json', report)
    lines = ['综合任务连续模型：冻结后对照结果', '完整比赛144场（每个模型48场）；专项测试192次（每个模型64次）。', '']
    for ref in ('original', 'v3'):
        lines.append('新模型 对比 '+ref)
        for metric, d in report['full'][ref]['metrics'].items():
            lines.append(f'  {metric}: 新 {d["candidate"]:.4f}，参照 {d["reference"]:.4f}，差值 {d["difference"]:+.4f}，95%区间 {d["interval95"]}')
    (root/'comparison.txt').write_text('\n'.join(lines)+'\n')
    return report
