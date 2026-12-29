"""Reproduce selected R2 games in a fresh directory, recording simulator snapshots only."""
import json, sys, gzip
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from scripts.arena import eval_tunnel_sentry7 as ev

src=Path('rm_runs/eval_2773_r5_v4_screen36_s30071000_20261228')
ckpt=Path('rm_runs/train_v4_r2_scoped_minibatch_17920_s0_20261227/tunnel_forward_final.pt').resolve()
def read(p):
    return json.loads(Path(p).read_text())

def capture(num):
    out=Path(sys.argv[1]).resolve()/str(num)
    out.mkdir(parents=True)
    r=next(x for x in read(src/'episodes.json') if x['seed']==30071000+num and x['system']=='r2_minibatch_final')
    spec=next(x for x in read(src/'specs.json') if x['seed']==r['seed'])
    cfg,_,allies=ev.register_pool_v2_in_config(read('configs/radar/adaptive_cross7_engineering_fresh_v1.json'),read('configs/league/pool_2773_v4.json'))
    work=out/r['system']/spec['suite']/(spec['opponent']+'__with__'+spec['teammate'])
    work.mkdir(parents=True)
    (work/'manifest.json').write_bytes((src/work.relative_to(out)/'manifest.json').read_bytes())
    cls=ev._TraceHeightArena
    orig=cls._motion_recorder
    with gzip.open(out/'live.gz','wt') as log:
        def record(self,frame,commands=None):
            if commands is None:
                if not log.tell():
                    (out/'sample.json').write_text(json.dumps(frame))
                row=[frame['time'],[frame['bases'][k]['hp'] for k in ('red','blue')],
                     [[a['id'],a['x'],a['y'],a['hp'],a['alive'],a.get('damage'),a.get('kills'),a.get('ammo'),a.get('max_hp')] for a in frame['robots']],
                     [e for e in frame.get('events',[]) if e['type']=='destroy']]
                print(json.dumps(row),file=log)
            return orig(self,frame,commands)
        with patch.object(cls,'_motion_recorder',record):
            result=ev._run_tunnel_game((cfg,r['system'],spec,allies[spec['teammate']],out,'replay',ckpt,None,ckpt,'scoped'))
    for key in ('duration_s','damage_dealt','deaths','win'):
        assert result['metrics'][key]==r['metrics'][key],key
    print(num,'OK',flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(8,mp_context=mp.get_context('spawn')) as pool:
        list(pool.map(capture,map(int,sys.argv[2:])))
