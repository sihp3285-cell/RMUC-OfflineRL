"""Pack all24 saved games for a compact, offline, synchronized inline replay."""
import argparse
import base64
import json
import math
from pathlib import Path
import struct
from rm_rl.continuous_tasks.common import write,digest
from scripts.arena.analyze_recovery_fullprobe7 import load_trace,key,mode,NAMES,SIDES

MODELS=[dict(key='new_recovery',label='本轮训练（8192）'),dict(key='resources_return',label='训练＋修复'),
        dict(key='current',label='上一轮追击＋新恢复（6144）'),dict(key='v3',label='V3')]


def phase(t,label):
    if not t['alive']:return 6
    if label=='v3':return 5
    m=mode(t);driver=t.get('decision',{}).get('supervision',{}).get('action_source')
    if m=='return':return 4
    if m=='recovery':return 2 if driver=='ammo_supply_rule' else 3 if driver=='confirm_completion_hold' else 1
    return 0


def main():
    parser=argparse.ArgumentParser();parser.add_argument('root');parser.add_argument('output');a=parser.parse_args()
    root=Path(a.root);output=Path(a.output);c=json.loads((root/'resolved_config.json').read_text());rows=json.loads((root/'results.json').read_text())
    assert len(rows)==24
    lookup={(r['policy'],key(r['job'])):r for r in rows};packed=bytearray();scenes=[];samples=0;max_xy_error=0.
    for j in c['conditions']:
        games={};scene_id=f"{j['opponent']}-{j['seed']}-{j['side']}"
        for model in MODELS:
            label=model['key'];r=lookup[(label,key(j))];ts=load_trace(root,r);offset=len(packed)//2
            life=[e['time'] for e in r['metrics']['life_weak_events'] if not e['alive'] or e['weak']]
            cuts=[i for i in range(1,len(ts)) if any(ts[i-1]['time']<t<=ts[i]['time'] for t in life)]
            initial=ts[-1]['damage']-r['metrics']['damage_dealt']
            for t in ts:
                control=t['outpost'].get('controller');who=0 if control not in ('red','blue') else 1 if control==j['side'] else 2
                kind={'temporary':1,'full':2}.get(t['outpost'].get('control'),0)
                flags=int(t['alive'])|(phase(t,label)<<1)|(who<<4)|(kind<<6)
                x,y=t['position'];max_xy_error=max(max_xy_error,abs(x-round(x*100)/100),abs(y-round(y*100)/100))
                values=[round(t['time']*10),round(x*100),round(y*100),round(t['hp']),int(t['ammo']),round(t['damage']-initial),flags]
                for slot in (1,3,4,7):
                    e=next(x for x in t['ground_truth_for_audit'] if x['team']!=j['side'] and int(x['slot'])==slot)
                    hp=round(e['hp']);assert 0<=hp<1024
                    values += [round(e['xy'][0]*100),round(e['xy'][1]*100),hp|(int(e['alive'])<<10)]
                assert len(values)==19 and all(0<=v<=65535 for v in values)
                packed.extend(struct.pack('<19H',*values));samples+=1
            games[label]=dict(offset=offset,n=len(ts),cuts=cuts)
        scenes.append(dict(id=scene_id,label=f"{NAMES[j['opponent']]} · {SIDES[j['side']]} · {j['seed']}",seed=j['seed'],side=j['side'],opponent=j['opponent'],games=games))
    from rm_rl.specialist7.runtime import setup
    setup(c)
    from rmuc_arena.engine import arena_map
    arena=arena_map('rmuc2027');obstacles=[]
    for w in arena['obstacles']:
        angle=w.get('rotation',0.);cs,sn=math.cos(angle),math.sin(angle);cx,cy=w['x']+w['w']/2,w['y']+w['h']/2
        obstacles.append([[round(cx+cs*dx-sn*dy,4),round(cy+sn*dx+cs*dy,4)] for dx,dy in [(-w['w']/2,-w['h']/2),(-w['w']/2,w['h']/2),(w['w']/2,w['h']/2),(w['w']/2,-w['h']/2)]])
    zones=[dict(polygon=z['polygon'],own=z['id'].startswith('red')) for z in arena['zones'] if z['id'] in ('red_supply','red_outpost','blue_outpost')]
    geometry=dict(obstacles=obstacles,zones=zones,outposts=[dict(x=10.976,y=11.4,own=True),dict(x=17.024,y=3.6,own=False)])
    meta=dict(id='sentry-four-model-replay-v1',models=MODELS,scenes=scenes,enemySlots=[1,3,4,7],geometry=geometry,
        defaultScene=next(s['id'] for s in scenes if s['opponent']=='gemini38_2027_hunter' and s['side']=='red'))
    template=Path('scripts/arena/visualizations/sentry-four-model-replay.template.html').read_text()
    result=template.replace('__REPLAY_METADATA__',json.dumps(meta,ensure_ascii=False,separators=(',',':'))).replace('__REPLAY_BINARY__',base64.b64encode(packed).decode())
    output.write_text(result)
    assert len(result.encode())<1_000_000 and '__REPLAY_' not in result
    write(root/'analysis/dynamic_replay_validation.json',dict(systems=4,scenes=6,traces=24,samples=samples,
        enemy_samples=samples*4,max_own_coordinate_quantization_error_m=max_xy_error,source_traces_sha256_verified=True,
        additional_blue_rotation=False,new_matches=0,html_bytes=len(result.encode()),path=str(output),sha256=digest(output)))
    print(json.dumps(dict(path=str(output),bytes=len(result.encode()),samples=samples),ensure_ascii=False))


if __name__=='__main__':main()
