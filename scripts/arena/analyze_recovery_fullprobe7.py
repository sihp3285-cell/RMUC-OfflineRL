"""Matched full-game statistics and time-coloured, truth-audited trajectories."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from rm_rl.continuous_tasks.common import write,digest

LABELS={'new_recovery':'修复前','resources_return':'需求＋回位'}
NAMES={'opus_assault':'Assault','gemini38_2027_hunter':'Hunter','trident':'Trident'}
SIDES={'red':'红方','blue':'蓝方'}


def key(job):return job['opponent'],job['seed'],job['side']


def load_trace(root,r):
    j=r['job'];p=root/'games'/r['policy']/f"{j['opponent']}-{j['seed']}-{j['side']}"/'trace.jsonl.gz'
    if not p.exists():
        c=json.loads((root/'resolved_config.json').read_text())
        if not c.get('source_probe') or r['policy'] not in ('new_recovery','resources_return'):raise FileNotFoundError(p)
        p=Path(c['source_probe'])/'games'/r['policy']/f"{j['opponent']}-{j['seed']}-{j['side']}"/'trace.jsonl.gz'
    if digest(p)!=r['trace_sha256']:raise ValueError('Trace changed')
    with gzip.open(p,'rt') as f:rows=[json.loads(line) for line in f]
    times=np.asarray([t['time'] for t in rows]);assert np.all(np.diff(times)>0)
    for t in rows:
        own=next(x for x in t['ground_truth_for_audit'] if x['team']==j['side'] and int(x['slot'])==7)
        # The environment already canonicalizes every audit XY to the viewer.
        np.testing.assert_allclose(t['position'],own['xy'],atol=1e-6,rtol=0)
        assert t['hp']==own['hp'] and t['alive']==own['alive']
        assert sum(x['team']!=j['side'] and int(x['slot']) in (1,3,4,7) for x in t['ground_truth_for_audit'])==4
    return rows


def mode(t):return t.get('decision',{}).get('mode',t.get('mode','chase'))


def main():
    p=argparse.ArgumentParser();p.add_argument('root');p.add_argument('--connected',action='store_true');a=p.parse_args();root=Path(a.root);out=root/'analysis';out.mkdir(exist_ok=True)
    plot_folder='trajectories_connected' if a.connected else 'trajectories'
    c=json.loads((root/'resolved_config.json').read_text());rows=json.loads((root/'results.json').read_text());s=json.loads((root/'summary.json').read_text())
    four='v3' in c['systems']
    labels={'new_recovery':'本轮训练（8192）','resources_return':'本轮训练＋修复','current':'上一轮追击＋新恢复（6144）','v3':'V3'} if four else LABELS
    expected=len(c['conditions'])*len(labels)
    assert len(rows)==expected and len({(r['policy'],key(r['job'])) for r in rows})==expected
    lookup={(r['policy'],key(r['job'])):r for r in rows};traces={(r['policy'],key(r['job'])):load_trace(root,r) for r in rows}
    paired=[]
    for j in c['conditions']:
        before=lookup[('new_recovery',key(j))]['metrics'];after=lookup[('resources_return',key(j))]['metrics']
        paired.append(dict(job=j,before={k:before[k] for k in ('win','damage_dealt','damage_dealt_per_alive_min','enemy_control_fraction','deaths')},
            after={k:after[k] for k in ('win','damage_dealt','damage_dealt_per_alive_min','enemy_control_fraction','deaths')},
            damage_delta=after['damage_dealt']-before['damage_dealt'],enemy_control_delta_pp=100*(after['enemy_control_fraction']-before['enemy_control_fraction'])))
    write(out/'paired_results.json',paired)
    b,n=s['new_recovery'],s['resources_return']
    comparison=dict(mean_damage_change_fraction=n['mean_damage']/max(1.,b['mean_damage'])-1,
        active_damage_change_fraction=n['mean_damage_per_alive_min']/max(1.,b['mean_damage_per_alive_min'])-1,
        enemy_control_change_pp=100*(n['mean_enemy_control_fraction']-b['mean_enemy_control_fraction']),
        wins_before=b['wins'],wins_after=n['wins'],deaths_before=b['total_deaths'],deaths_after=n['total_deaths'])
    write(out/'comparison.json',comparison)
    write(out/'plot_validation.json',dict(traces=len(traces),samples=sum(len(t) for t in traces.values()),
        own_xy_hp_alive_matches_native_truth=True,enemies_per_sample=4,coordinate_source='already canonical in stored trace; no extra blue rotation',
        monotonic_time=True,truth_used_for_actor=False))
    description='Assault、Hunter、Trident各红蓝一场，四套系统各6场，共24场同条件对照。本轮训练/加修复的12场从刚完成的完整比赛导入；为补全用户指定对比，另新增上一轮追击＋新恢复/V3的12场，没有将导入重复计为新增比赛。' if four else 'Assault、Hunter、Trident各红蓝一场；修复前与保留的“需求＋回位”各6场，共12场新增完整比赛。'
    lines=['# 换种子整场对照：伤害、敌控与轨迹','',
        description+'本轮训练指旧追击＋本轮选中的8192恢复＋候选执行；加修复指在该组合上增加需求识别与恢复后回位；上一轮追击＋新恢复为旧追击＋6144恢复＋上一轮执行。各组同种子、同队友和对手、同7m禁对空规则，网络冻结、自动脱困关闭。这是完整系统的开发对照，没有自动推广。','',
        '| 系统 | 胜/6 | 场均累计伤害 | 每存活分钟伤害（各局均值） | 己方前哨被敌控比例（各局均值） | 总死亡 |',
        '|---|---:|---:|---:|---:|---:|']
    for label,name in labels.items():
        m=s[label];lines.append(f"| {name} | {m['wins']:g} | {m['mean_damage']:.1f} | {m['mean_damage_per_alive_min']:.1f} | {m['mean_enemy_control_fraction']:.2%} | {m['total_deaths']:g} |")
    lines += ['',f"场均伤害变化 {comparison['mean_damage_change_fraction']:+.2%}；每存活分钟伤害变化 {comparison['active_damage_change_fraction']:+.2%}；敌控变化 {comparison['enemy_control_change_pp']:+.2f} 个百分点。",'',
        '“场均累计伤害”是哨兵原生伤害计数增量的每局算术平均；每存活分钟伤害按各局累计伤害×60/存活秒数后再平均。敌控包含己方前哨由敌方临时或完全控制的时间，不是全地图占领率。全部原生完整终局，可能因比赛规则提前结束。','',
        '| 场次 | 修复前伤害 | 修复后伤害 | 修复前敌控 | 修复后敌控 | 修复前/后胜负 |',
        '|---|---:|---:|---:|---:|---|']
    for r in paired:
        j=r['job'];x,y=r['before'],r['after'];win=lambda m:'胜' if m['win'] else '负'
        lines.append(f"| {NAMES[j['opponent']]} / {j['side']} / {j['seed']} | {x['damage_dealt']:.0f} | {y['damage_dealt']:.0f} | {x['enemy_control_fraction']:.2%} | {y['enemy_control_fraction']:.2%} | {win(x)} / {win(y)} |")
    if four:
        lines += ['', '## 四组逐场结果','', '| 场次 | 本轮训练 | 训练＋修复 | 上一轮追击＋新恢复 | V3 |','|---|---|---|---|---|']
        for j in c['conditions']:
            columns=[]
            for label in labels:
                m=lookup[(label,key(j))]['metrics'];columns.append(f"{'胜' if m['win'] else '负'}；伤害{m['damage_dealt']:.0f}；敌控{m['enemy_control_fraction']:.1%}")
            lines.append('| '+NAMES[j['opponent']]+'/'+SIDES[j['side']]+' | '+' | '.join(columns)+' |')
        lines += ['', 'V3使用其原有任务逻辑，未记录统一的恢复模式；图上没有橙色恢复标记不代表V3没有恢复行为。四组保留各自执行逻辑，跨组差异不能全部归因于网络权重。']
    lines += ['', '六条件小样本会受对手和阵营影响，不能代替独立终测。所有轨迹使用本轮实际存档，没有沿用上一轮6/6的轨迹。','',
        f"![保留候选六场时序轨迹]({(out/plot_folder/'candidate_overview.png').resolve()})",'',
        '每点约1秒，颜色为比赛时刻；橙色方框为恢复、紫色菱形为回位、灰色叉为阵亡采样；虚线为敌方地面1/3/4/7号轨迹，仅赛后绘图。红蓝均旋转到己方在左，地图28×15m，中线x=14m。采样点连接不证明连续可行走；较大跳点断开。','']
    for j in c['conditions']:
        name=f"{j['opponent']}-{j['seed']}-{j['side']}.png"
        description='四组时序轨迹' if four else '修复前后轨迹及血量'
        lines.append(f"- [{NAMES[j['opponent']]} / {j['side']}：{description}]({(out/plot_folder/name).resolve()})")
    if a.connected:lines += ['', '连线版按相邻时刻连接实际采样点，颜色代表时间；已在阵亡、复活、采样间断和超过4m跳点处断开。连线不能替代原生高频运动轨迹。']
    (root/('RESULT_CONNECTED.md' if a.connected else 'RESULT.md')).write_text('\n'.join(lines)+'\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import Normalize
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon
    from rm_rl.specialist7.runtime import setup
    setup(c)
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc')
    if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams['axes.unicode_minus']=False
    from rmuc_arena.engine import arena_map
    arena=arena_map('rmuc2027');target=out/plot_folder;target.mkdir(exist_ok=True)

    def base_map(ax):
        for w in arena['obstacles']:
            center=np.array([w['x']+w['w']/2,w['y']+w['h']/2]);angle=w.get('rotation',0.)
            corners=np.array([[-1,-1],[-1,1],[1,1],[1,-1]])*np.array([w['w']/2,w['h']/2])
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            ax.add_patch(Polygon(corners@rotation.T+center,facecolor='#e7e9ed',edgecolor='#c4c8cf',lw=.4,zorder=0))
        for z in arena['zones']:
            if z['id'] not in ('red_supply','red_outpost','blue_outpost'):continue
            if z.get('polygon'):ax.add_patch(Polygon(z['polygon'],facecolor='#b5d8b1' if z['id']=='red_supply' else '#e9c2bf',alpha=.25,edgecolor='none',zorder=0))
        ax.axvline(14,color='#9298a2',ls='--',lw=.7)
        ax.scatter([10.976,17.024],[11.4,3.6],s=65,marker='*',c=['#bd3535','#3366aa'],zorder=2)
        ax.set(xlim=(0,28),ylim=(0,15),aspect='equal',xlabel='x (m)',ylabel='y (m)');ax.grid(alpha=.13)

    def map_plot(ax,ts,j,title,metrics,compact=False):
        base_map(ax);xy=np.asarray([t['position'] for t in ts]);times=np.asarray([t['time'] for t in ts]);alive=np.array([t['alive'] for t in ts])
        for slot,color in zip((1,3,4,7),('#bb5158','#cf8045','#8874af','#9d8474')):
            ps=[];last=None
            for t in ts:
                r=next(x for x in t['ground_truth_for_audit'] if x['team']!=j['side'] and int(x['slot'])==slot)
                point=np.asarray(r['xy'],float) if r['alive'] else np.array([np.nan,np.nan])
                if last is not None and np.isfinite(point).all() and np.isfinite(last).all() and np.linalg.norm(point-last)>4.:ps.append([np.nan,np.nan])
                ps.append(point);last=point
            ps=np.asarray(ps);ax.plot(ps[:,0],ps[:,1],ls='--',lw=.7,alpha=.45,c=color,zorder=1)
            ids=np.flatnonzero(np.isfinite(ps[:,0]))
            if len(ids):ax.text(*ps[ids[-1]],f'E{slot}',c=color,fontsize=6)
        if a.connected:
            life=[e['time'] for e in metrics['life_weak_events'] if not e['alive'] or e['weak']]
            indices=[i for i in range(len(ts)-1) if alive[i] and alive[i+1] and times[i+1]-times[i]<=1.1
                and np.linalg.norm(xy[i+1]-xy[i])<=4. and not any(times[i]<t<=times[i+1] for t in life)]
            if indices:
                segments=np.asarray([[xy[i],xy[i+1]] for i in indices]);line=LineCollection(segments,cmap='viridis',norm=Normalize(0,420),linewidths=1.35 if compact else 1.7,alpha=.9,zorder=3)
                line.set_array(np.asarray([(times[i]+times[i+1])/2 for i in indices]));ax.add_collection(line)
                for i in indices[::25]:
                    delta=xy[i+1]-xy[i]
                    if np.linalg.norm(delta)>.3:
                        ax.annotate('',xy=xy[i]+delta*.85,xytext=xy[i]+delta*.2,arrowprops=dict(arrowstyle='->',color=plt.cm.viridis(times[i]/420),lw=.8),zorder=4)
        point_size=(3 if compact else 4) if a.connected else (10 if compact else 14)
        ax.scatter(xy[alive,0],xy[alive,1],c=times[alive],cmap='viridis',s=point_size,vmin=0,vmax=420,zorder=3)
        if np.any(~alive):ax.scatter(xy[~alive,0],xy[~alive,1],marker='x',s=10,c='#a0a0a0',alpha=.3,zorder=2)
        for m,marker,color in [('recovery','s','#ed8b23'),('return','D','#cc40bd')]:
            ids=[i for i,t in enumerate(ts) if t['alive'] and mode(t)==m]
            if ids:ax.scatter(xy[ids,0],xy[ids,1],marker=marker,facecolors='none',edgecolors=color,s=24,zorder=4,label={'recovery':'恢复','return':'回位'}[m])
        ax.annotate('起点',xy[0],xytext=(4,5),textcoords='offset points',fontsize=7,c='#333333')
        ax.annotate('终点',xy[-1],xytext=(4,-11),textcoords='offset points',fontsize=7,c='#333333')
        marked=[xy[0]]
        for second in (120,240,360):
            i=int(np.argmin(np.abs(times-second)))
            if min(np.linalg.norm(xy[i]-point) for point in marked)<1.:continue
            ax.annotate(str(second),xy[i],xytext=(3,5),textcoords='offset points',fontsize=6,c='#374151');marked.append(xy[i])
        outcome='胜' if metrics['win'] else '负'
        ax.set_title(f"{title} | {outcome} | 伤害 {metrics['damage_dealt']:.0f} | 敌控 {metrics['enemy_control_fraction']:.1%}",fontsize=9)
        if ax.get_legend_handles_labels()[0]:ax.legend(loc='upper right',fontsize=6)

    def hp_plot(ax,ts):
        time=np.asarray([t['time'] for t in ts]);hp=np.asarray([t['hp'] for t in ts])
        ax.step(time,hp,where='post',lw=1,c='#3c6d9c')
        for t in ts:
            m=mode(t)
            if m in ('recovery','return'):ax.axvspan(t['time']-1,t['time'],color='#ed8b23' if m=='recovery' else '#cc40bd',alpha=.15,lw=0)
        ax.set(xlim=(0,420),ylim=(-5,420),xlabel='比赛时刻（秒）',ylabel='血量 HP');ax.grid(alpha=.15)

    fig,axes=plt.subplots(3,2,figsize=(15.5,13.5),constrained_layout=True)
    fig.set_constrained_layout_pads(w_pad=.06,h_pad=.13,hspace=.08,wspace=.03)
    for i,(ax,j) in enumerate(zip(axes.flat,c['conditions'])):
        r=lookup[('resources_return',key(j))];map_plot(ax,traces[('resources_return',key(j))],j,f"{NAMES[j['opponent']]} / {SIDES[j['side']]} / {j['seed']}",r['metrics'],True)
        if i<4:ax.set_xlabel('')
        if i%2:ax.set_ylabel('')
    fig.suptitle('需求＋回位：本轮六场完整比赛'+('（时序连线）' if a.connected else '')+'\n'+('实线颜色' if a.connected else '点色')+'表示时间；虚线 E1/3/4/7 为敌方（仅赛后审计）',fontsize=12)
    fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,420),cmap='viridis'),ax=list(axes.flat),label='比赛时刻（秒）',shrink=.7,pad=.02)
    fig.savefig(target/'candidate_overview.png',dpi=135);plt.close(fig)
    for j in c['conditions']:
        if four:
            fig,axes=plt.subplots(2,2,figsize=(15,10.3),constrained_layout=True)
            for ax,(label,name) in zip(axes.flat,labels.items()):
                r=lookup[(label,key(j))];map_plot(ax,traces[(label,key(j))],j,name,r['metrics'])
            color_axes=list(axes.flat);title='同种子四组完整系统对照'
        else:
            fig,axes=plt.subplots(2,2,figsize=(15,7.8),gridspec_kw=dict(height_ratios=[3.8,1.25]),constrained_layout=True)
            for i,label in enumerate(labels):
                r=lookup[(label,key(j))];ts=traces[(label,key(j))];map_plot(axes[0,i],ts,j,labels[label],r['metrics']);hp_plot(axes[1,i],ts)
            color_axes=list(axes[0]);title='同一组冻结网络，修复前后对照'
        fig.suptitle(f"{NAMES[j['opponent']]} / {SIDES[j['side']]} / {j['seed']}：{title}",fontsize=12)
        fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0,420),cmap='viridis'),ax=color_axes,label='比赛时刻（秒）',shrink=.8,pad=.02)
        fig.savefig(target/f"{j['opponent']}-{j['seed']}-{j['side']}.png",dpi=135);plt.close(fig)


if __name__=='__main__':main()
