"""P1 frozen unarmed station benchmark only. One pair per archived start."""
import json
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from . import collect, confirm
from .cases import RUNS, read, HORIZON

OUT=RUNS/'station_memory_p1_20261213'

class Reset(collect.Proposal):
    def predict(self, obs, task, zone):
        self.hidden=None
        return super().predict(obs,task,zone)

def pair(case):
    key=case['key']
    old=read(RUNS/'station_confirm_20261212_v1/traces'/f'{key}-ppo8192.json')
    base=collect.episode(case,'ppo8192')
    assert base['trace']==old['trace'] and base['passed']==old['passed']
    with patch.object(collect,'Proposal',Reset):
        reset=collect.episode(case,'ppo8192')
    assert base['startup']==reset['startup'] and base['trace'][0]==reset['trace'][0]
    def metrics(r):
        return dict(success=r['passed'],cost=r['completion_s'] if r['passed'] else HORIZON,
                    stalled=r['stalled'],steps=len(r['trace']),stop=r['stop'])
    row=dict(key=key,seed=case['seed'],group=case['group'],side=case['side'],
             normal=metrics(base),reset=metrics(reset))
    (OUT/f'{key}.json').write_text(json.dumps(row))
    return key

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases=list(confirm.fresh_cases())
    assert len(cases)==72 and len(set(c['key'] for c in cases))==72
    with ProcessPoolExecutor(5) as pool:
        for i,key in enumerate(pool.map(pair,cases)):
            if (i+1)%12==0: print(i+1,flush=True)
