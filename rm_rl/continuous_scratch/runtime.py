import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import traceback
import numpy as np
from .env import Env


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)


def fingerprint(c):
    h=hashlib.sha256(json.dumps(c,sort_keys=True).encode())
    for p in sorted(Path(__file__).parent.glob('*.py')):h.update(p.name.encode());h.update(p.read_bytes())
    root=Path(__file__).parent.parent
    for p in [root/'continuous/control.py',root/'continuous/env.py',root/'waypoint/protocol27.py',
              root/'waypoint/protocol27_sim.py',root/'waypoint/radar.py',Path(c['executor']),
              Path(c['app'])/'config/rules.json',Path(c['app'])/'rmuc_arena/sdk.py']:h.update(p.read_bytes())
    return h.hexdigest()


def worker(pipe,c,index,count,stage):
    env=None
    def reset():
        nonlocal count
        serial=count*c['workers']+index;count+=1
        return env.reset(c['train_seed_start']+serial,('red','blue')[serial%2],stage)
    try:
        env=Env(c);pipe.send(dict(ok=True,value=reset()))
        while True:
            op,payload=pipe.recv()
            if op=='close':break
            if op=='stage':stage=payload;continue
            if op!='step':raise ValueError(op)
            result=env.step(payload)
            if result['done']:
                result['terminal_obs']=result['obs'];result['terminal_privileged']=result['privileged']
                result.update(reset())
            result['episode_count']=count
            pipe.send(dict(ok=True,value=result))
    except EOFError:pass
    except BaseException:
        try:pipe.send(dict(ok=False,error=traceback.format_exc()))
        except (OSError,EOFError):pass
    finally:
        if env is not None:env.close()
        pipe.close()


class Parallel:
    def __init__(self,c,stage,counts=None):
        ctx=mp.get_context('spawn');self.pipes=[];self.processes=[]
        counts=counts or [0]*c['workers']
        try:
            for i in range(c['workers']):
                a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,c,i,counts[i],stage),daemon=True)
                p.start();b.close();self.pipes.append(a);self.processes.append(p)
            self.initial=self.receive()
        except BaseException:self.close();raise

    def receive(self):
        rows=[]
        for pipe in self.pipes:
            if not pipe.poll(180):raise TimeoutError('spatial exercise worker timed out')
            r=pipe.recv()
            if not r['ok']:raise RuntimeError(r['error'])
            rows.append(r['value'])
        return rows

    def step(self,goals):
        for pipe,goal in zip(self.pipes,goals):pipe.send(('step',goal))
        return self.receive()

    def set_stage(self,stage):
        for pipe in self.pipes:pipe.send(('stage',stage))

    def close(self):
        for pipe in self.pipes:
            try:pipe.send(('close',None))
            except (OSError,EOFError):pass
        for p in self.processes:
            p.join(2)
            if p.is_alive():p.terminate();p.join(2)
        for pipe in self.pipes:pipe.close()


def stack(rows,key):return np.stack([r[key] for r in rows]).astype(np.float32)
