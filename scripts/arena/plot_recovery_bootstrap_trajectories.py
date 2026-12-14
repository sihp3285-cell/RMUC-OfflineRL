"""Export archived candidate trajectories with native time and life breaks."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


def read(path):
    return json.loads(path.read_text())


def polygon(box):
    p=np.array([[-.5,-.5],[.5,-.5],[.5,.5],[-.5,.5]])*[box['w'],box['h']]
    angle=box.get('rotation',0)
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    return np.round(p@rotation.T+[box['x']+box['w']/2,box['y']+box['h']/2],4).tolist()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=ROOT/'rm_runs/radar27_recovery_bootstrap_v1')
    parser.add_argument('--fragment',type=Path)
    args=parser.parse_args();root=args.run.resolve()
    from rm_rl.recovery_bootstrap.common import verify
    manifest=read(root/'manifest.json');verify(manifest['config'])
    arena=read(Path(manifest['config']['app'])/'config/rules.json')['maps']['rmuc2027']
    names={'trident':'Trident','opus_assault':'Assault','gemini38_2027_hunter':'Hunter','opus_guard':'Guard','step5_2027_echo':'Echo'}
    order={'trident':0,'opus_assault':1,'gemini38_2027_hunter':2,'opus_guard':3,'step5_2027_echo':4}
    rows=sorted([r for r in read(root/'full_development/results.json') if r['policy']=='candidate'],
                key=lambda r:(order[r['job']['opponent']],r['job']['side']=='blue'))
    games=[]
    for row in rows:
        job=row['job'];key=f"{job['opponent']}-{job['seed']}-{job['side']}"
        path=root/f'full_development/candidate/{key}/trace.jsonl.gz'
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['trace_sha256']
        with gzip.open(path,'rt') as handle:trace=[json.loads(line) for line in handle]
        deaths=[e['time'] for e in row['metrics']['life_weak_events'] if not e['alive']]
        points=[];enemy_points=[]
        slots=(1,3,4,7)
        for i,t in enumerate(trace):
            before=trace[i-1] if i else None
            split=(before is None or not(before['alive'] and t['alive']) or any(before['time']-1e-6<=d<t['time']+.1 for d in deaths))
            points.append([round(t['time'],3),round(t['position'][0],4),round(t['position'][1],4),round(t['hp'],1),
                           int(t['alive']),int(t['mode']=='recovery'),int(split)])
            own=next(e for e in t['ground_truth_for_audit'] if e['team']==job['side'] and e['slot']==7)
            assert np.allclose(own['xy'],t['position'],atol=1e-8)
            enemies={e['slot']:e for e in t['ground_truth_for_audit'] if e['team']!=job['side']}
            assert set(enemies)==set(slots)
            prior={e['slot']:e for e in before['ground_truth_for_audit'] if e['team']!=job['side']} if before else {}
            erows=[]
            for slot in slots:
                e=enemies[slot];previous=prior.get(slot)
                assert np.isfinite([*e['xy'],e['hp']]).all()
                if e['alive']:assert 0<=e['xy'][0]<=28 and 0<=e['xy'][1]<=15
                interrupted=(previous is None or not(previous['alive'] and e['alive']) or
                             np.linalg.norm(np.asarray(e['xy'])-previous['xy'])>8*(t['time']-before['time']))
                erows.append([round(e['xy'][0],3),round(e['xy'][1],3),round(e['hp'],1),int(e['alive']),int(interrupted)])
            enemy_points.append(erows)
        assert len(points)==420 and all(a[0]<b[0] for a,b in zip(points,points[1:]))
        assert all(0<=r[1]<=28 and 0<=r[2]<=15 for r in points if r[4])
        side='红方' if job['side']=='red' else '蓝方'
        games.append(dict(id=key,label=f"{names[job['opponent']]} · {side} · {'胜' if row['metrics']['win'] else '负'}",
                          opponent=names[job['opponent']],side=side,win=bool(row['metrics']['win']),seed=job['seed'],
                          deaths=row['metrics']['deaths'],points=points,enemy_points=enemy_points,trace_sha256=row['trace_sha256']))
    geometry=dict(obstacles=[polygon(w) for w in arena['obstacles'] if 'roof' not in w.get('id','')],
                  terrain=[t['polygon'] for t in arena['terrain'] if t['kind']=='platform'],
                  outposts=[dict(side=side,x=xy[0],y=xy[1]) for side,xy in arena['outposts'].items()],
                  zones=[dict(id=z['id'],kind=z['kind'],polygon=z.get('polygon'),x=z['x'],y=z['y']) for z in arena['zones']
                         if z['id'] in ('red_supply','red_central','red_outpost','blue_supply')])
    data=dict(system='冻结追击＋本轮新恢复',checkpoint='ppo/step-6144.pt',duration=420,coordinate_frame='己方朝向统一，全场28×15m，中线x14m',
              fields=['time_s','x_m','y_m','hp','alive','recovery_mode','break_before'],
              enemy_slots=[dict(slot=slot,role=role) for slot,role in [(1,'重型'),(3,'步兵'),(4,'步兵'),(7,'哨兵')]],
              enemy_fields=['x_m','y_m','hp','alive','break_before'],enemy_source='Archived post-match audit; not policy observations',
              geometry=geometry,games=games)
    out=root/'analysis/trajectories';out.mkdir(parents=True,exist_ok=True)
    if (out/'trajectory_data.json').exists():
        original=read(out/'trajectory_data.json')
        assert {g['id']:g['points'] for g in original['games']}=={g['id']:g['points'] for g in games}
    (out/'trajectory_data.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':'))+'\n')
    if args.fragment:
        html=args.fragment.read_text();payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c')
        html,n=re.subn(r'(<script type="application/json" id="rmuc-replay-data">)[\s\S]*?(</script>)',lambda m:m[1]+payload+m[2],html)
        assert n==1 and len(html.encode())<1000000
        args.fragment.write_text(html)
    figures(out,data)
    verify(manifest['config'])
    print(json.dumps(dict(games=len(games),samples=sum(len(g['points']) for g in games),enemy_samples=sum(len(g['enemy_points'])*4 for g in games),duration=420,
                          output=str(out),matches_run=0,training_steps=0),ensure_ascii=False))


def figures(out,data):
    os.environ.setdefault('MPLCONFIGDIR','/tmp/rmuc-trajectory-mpl')
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt,font_manager,colors
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Polygon
    font=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    font_manager.fontManager.addfont(str(font));plt.rcParams['font.family']='Noto Sans CJK JP'
    plt.rcParams['axes.unicode_minus']=False
    cmap=plt.get_cmap('turbo');norm=colors.Normalize(0,420)
    def panel(ax,game,labels=False):
        for p in data['geometry']['terrain']:ax.add_patch(Polygon(p,facecolor='#e4e7eb',edgecolor='none',alpha=.25,zorder=0))
        for p in data['geometry']['obstacles']:ax.add_patch(Polygon(p,facecolor='#bdc4cb',edgecolor='none',alpha=.45,zorder=1))
        for z in data['geometry']['zones']:
            if z['id'] in ('red_supply','blue_supply'):
                ax.add_patch(Polygon(z['polygon'],facecolor='#bde3c8',edgecolor='#75a785',alpha=.7,zorder=1));ax.text(z['x'],z['y']+.4,'己方补给' if z['id']=='red_supply' else '敌方补给',ha='center',color='#2b5d3e',fontsize=8,zorder=2)
        ax.axvline(14,color='#69747e',lw=.9,ls='--',zorder=2)
        ax.text(7,14.7,'己方半场',ha='center',va='top',fontsize=9,color='#59616a')
        ax.text(21,14.7,'敌方半场',ha='center',va='top',fontsize=9,color='#59616a')
        for post in data['geometry']['outposts']:
            ax.scatter(post['x'],post['y'],s=24,c='#626c76',marker='D',zorder=2)
            ax.text(post['x']+.35,post['y']+.45,'己方前哨' if post['side']=='red' else '敌方前哨',fontsize=8,color='#3d4853',zorder=2)
        enemies=np.asarray(game['enemy_points'])
        for j,spec in enumerate(data['enemy_slots']):
            e=enemies[:,j,:];exy=e[:,:2]
            segments=[np.stack([exy[i-1],exy[i]]) for i in range(1,len(e)) if not e[i,4]]
            ax.add_collection(LineCollection(segments,colors='#a5445b',linewidths=.7,linestyles='dashed',alpha=.35,zorder=3))
            x,y=exy[-1];alive=bool(e[-1,3]);color='#a5445b' if alive else '#747980'
            if alive:ax.scatter(x,y,s=42,marker='D',facecolors='none',edgecolors=color,linewidths=1.1,zorder=8)
            else:ax.scatter(x,y,s=42,marker='x',color=color,linewidths=1.1,zorder=8)
            ax.annotate(f"敌{spec['slot']}{'' if alive else '×'}",(x,y),xytext=(5 if x<26 else -36,6+10*j),textcoords='offset points',fontsize=8,color=color,
                        arrowprops=dict(arrowstyle='-',color=color,lw=.5),zorder=9)
        r=np.asarray(game['points']);xy=r[:,1:3];live=r[:,4]>.5
        seg=[np.stack([xy[i-1],xy[i]]) for i in range(1,len(r)) if not r[i,6]]
        ts=[r[i,0] for i in range(1,len(r)) if not r[i,6]]
        lc=LineCollection(seg,cmap=cmap,norm=norm,linewidths=1.,alpha=.55,zorder=3);lc.set_array(np.array(ts));ax.add_collection(lc)
        for mode,marker,size in [(0,'o',9),(1,'^',19)]:
            take=live&(r[:,5]==mode);ax.scatter(xy[take,0],xy[take,1],c=r[take,0],cmap=cmap,norm=norm,s=size,marker=marker,linewidths=0,alpha=.9,zorder=4)
        for i in range(1,len(r)):
            if int(r[i,0])%30==0 and not r[i,6] and np.linalg.norm(xy[i]-xy[i-1])>.2:
                ax.annotate('',xy=xy[i],xytext=xy[i-1],arrowprops=dict(arrowstyle='->',color=cmap(norm(r[i,0])),lw=1.1),zorder=5)
        start=np.where(live)[0][0];end=np.where(live)[0][-1]
        ax.scatter(*xy[start],s=75,marker='*',c='#165329',edgecolors='white',linewidths=.6,zorder=7)
        ax.scatter(*xy[end],s=46,marker='s',facecolors='none',edgecolors='#282d33',linewidths=1.2,zorder=7)
        for i in range(1,len(r)):
            if r[i-1,4] and not r[i,4]:ax.scatter(*xy[i],s=30,marker='x',color='#26292c',linewidths=1.,zorder=6)
        if labels:
            for t in (60,120,180,240,300,360,420):
                i=int(np.argmin(abs(r[:,0]-t)))
                if live[i]:
                    ax.annotate(f'{r[i,0]:.0f}s',xy[i],xytext=(8,(i//60%3-1)*12),textcoords='offset points',fontsize=8,
                                bbox=dict(boxstyle='round,pad=.15',fc='white',ec='none',alpha=.85),zorder=8)
        ax.set(xlim=(0,28),ylim=(0,15),xlabel='x（米）',ylabel='y（米）',title=game['label'])
        ax.set_aspect('equal');ax.grid(alpha=.13);ax.tick_params(labelsize=9)
    for game in data['games']:
        fig,ax=plt.subplots(figsize=(11,7),layout='constrained');panel(ax,game)
        bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,pad=.025,fraction=.045,ticks=range(0,421,60));bar.set_label('比赛时刻（秒）')
        fig.suptitle('本轮新组合 · 哨兵实际轨迹',fontsize=15)
        fig.supxlabel('● 冻结追击　▲ 新恢复　★ 首个位置　□ 最后存活位置　× 死亡\n红色虚线：敌方完整轨迹；敌1重型、敌3/4步兵、敌7哨兵；编号标420秒位置。',fontsize=9)
        fig.savefig(out/(game['id']+'.png'),dpi=160);plt.close(fig)
    fig,axes=plt.subplots(5,2,figsize=(18,26),layout='constrained')
    for ax,game in zip(axes.flat,data['games']):panel(ax,game)
    bar=fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=axes,location='bottom',pad=.015,fraction=.022,ticks=range(0,421,60));bar.set_label('比赛时刻（秒）：由早到晚')
    fig.suptitle('本轮新组合：10场完整比赛轨迹（每点约1秒）',fontsize=17)
    fig.supxlabel('● 冻结追击　▲ 新恢复　★ 首个位置　□ 最后存活位置　× 死亡\n红色虚线：敌方轨迹；敌1重型、敌3/4步兵、敌7哨兵；编号标420秒位置。\n全场28×15米；中线x=14米；红蓝朝向统一；死亡/复活处断线。',fontsize=11)
    fig.savefig(out/'all-10-time-colored.png',dpi=160);plt.close(fig)


if __name__=='__main__':main()
