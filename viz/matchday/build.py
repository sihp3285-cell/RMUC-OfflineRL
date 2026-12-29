"""Build a standalone viewer, joining 10 Hz engine exports to archived decision records."""
from pathlib import Path
import gzip, json, hashlib, sys

here = Path(__file__).resolve().parent
root = here.parents[1]
rs = json.loads((root/'rm_runs/eval_2773_r5_v4_screen36_s30071000_20261228/episodes.json').read_text())
arena = json.loads((root/'arena_ref/arena-tunnel-sentry-v1/app/config/rules.json').read_text())['maps']['rmuc2027']
ids = [f'{team}-{slot}' for team in ('red','blue') for slot in (1,3,4,7)]


def extract(num,title,note):
    r = next(r for r in rs if r['seed']==30071000+num and r['system']=='r2_minibatch_final')
    metrics = r['metrics']
    assert metrics['finished'] and metrics['win']
    p = Path(r['trace_path'])
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['trace_sha256']
    side = r['side']
    hero = ids.index(side+'-7')
    with gzip.open(p) as archive:
        anchors = {round(f['time'],3): f for f in map(json.loads, archive)}

    terminal = max(anchors)

    def control(team,k):
        key = 'ally' if team==side else 'enemy'
        for owner in ['ally','enemy']:
            for level in ['full','temporary']:
                a = rf[key+'.'+k+'.'+owner+'_control_'+level]
                if a['valid'] and a['value']>.5:
                    return ('R' if (owner=='ally')==(side=='red') else 'B')+level[0]
        return '-' if all(rf[key+'.'+k+'.'+o+'_control_none']['valid'] and rf[key+'.'+k+'.'+o+'_control_none']['value']>.5 for o in ('ally','enemy')) else '?'

    frames, events = [], []
    old = {}
    state = dict(c=['?']*4,u='',g=None,m=None)
    # Search fresh runs first. Corruption in the selected file must fail the build.
    path = next(Path(folder)/str(num)/'live.gz' for folder in sys.argv[1:]
                if (Path(folder)/str(num)/'live.gz').exists())
    with gzip.open(path) as engine:
        for time, bases, robots, kills in map(json.loads, engine):
            time = round(time,3)
            assert not frames or 0 < time-frames[-1]['t'] < .101
            by_id = {b[0]: b for b in robots}
            bots = [[round(x,3),round(y,3),round(hp),int(alive),round(dmg),kills_n,ammo,round(cap)]
                    for _,x,y,hp,alive,dmg,kills_n,ammo,cap in (by_id[i] for i in ids)]
            if time in anchors:
                f = anchors.pop(time)
                assert round(f['damage'])==bots[hero][4] and round(f['hp'])==bots[hero][2], (num,time)
                for robot in f['ground_truth_for_audit']:
                    live = by_id[f"{robot['team']}-{robot['slot']}"]
                    x,y = robot['xy']
                    if side=='blue':
                        x,y = 28-x,15-y
                    assert abs(live[1]-x)<1e-5 and abs(live[2]-y)<1e-5
                    assert live[4]==robot['alive'] and abs(live[3]-robot['hp'])<1e-5
                rf = f['received_fields']
                g = f['goal']
                if g and side=='blue':
                    g = [28-g[0],15-g[1]]
                s = f['decision']['supervision']
                counts = s['comp_tick_counts']
                mode = next((k[-1] for k,v in counts.items() if v>old.get(k,0)),None)
                old = counts
                state = dict(c=[control(t,k) for t in ['red','blue'] for k in ['base','outpost']],
                             u=s.get('action_source'),g=g,m=mode)
            for e in kills:
                events.append([time,ids.index(e['killer']) if e.get('killer') in ids else -1,
                               ids.index(e['robot']),round(e['x'],3),round(e['y'],3)])
            # The 100 ms export may miss an event from the first 50 ms substep.
            # Match only unique opposing transitions, never guess among multiple victims.
            if frames:
                prev = frames[-1]['b']
                explicit = [e for e in events if e[0]==time]
                for team in (0,1):
                    gained = [i for i,b in enumerate(bots) if i//4==team and
                              b[5]>prev[i][5] and not any(e[1]==i for e in explicit)]
                    lost = [i for i,b in enumerate(bots) if i//4!=team and
                            prev[i][3] and not b[3] and not any(e[2]==i for e in explicit)]
                    for i in gained:
                        v = lost[0] if len(gained)==len(lost)==1 else -1
                        events.append([time,i,v,*(bots[v][:2] if v>=0 else [None,None]),'paired' if v>=0 else 'unknown'])
            frames.append(dict(t=time,b=bots,h=list(map(round,bases)),**state))
    assert not anchors and time==terminal and bots[hero][4]==round(metrics['damage_dealt'])
    assert all(sum(e[1]==i for e in events)==b[5] for i,b in enumerate(bots)), (num,'kill totals')
    deaths = sum(a['b'][hero][3]>b['b'][hero][3] for a,b in zip(frames,frames[1:]))
    assert deaths == metrics['deaths'], (num,deaths,metrics['deaths'])
    print(num,time,len(frames),bots[hero][4:6],metrics['deaths'],len(events),bases)
    return dict(name='R2',title=title,note=note,side=side,seed=r['seed'],opp=r['opponent'],
                ally=r['teammate'],frames=frames,deaths=metrics['deaths'],events=events)


games = [extract(*args) for args in [
    (54,'中场堡垒','持续输出 · 对方基地归零'),
    (65,'东北大学风格','同步快攻 · 看开局接战和回撤'),
    (68,'西安交大风格','阵地消耗 · 红方视角'),
    (71,'下路交叉封锁','下路受压 · 看重返战场的路线'),
    (58,'双翼轮转','双翼牵制 · 提前结束的胜局'),
    (52,'前哨强攻','生存表现 · 全局仅两次阵亡'),
    (66,'石油华东风格','后程反击 · 留意最后一分钟的基地血量'),
    (69,'西安交大风格','阵地消耗 · 蓝方高频再入场')]]
data = json.dumps(dict(games=games,arena={k:arena[k] for k in ['terrain','zones','obstacles','bases','outposts']}),
                  ensure_ascii=False,separators=(',',':'),allow_nan=False)
(here/'RMUC.html').write_text((here/'template.html').read_text().replace('__DATA__',data))
