import hashlib
import json
import multiprocessing as mp
import traceback
from pathlib import Path
import numpy as np
from .env import CoordinateEnv


def config(path):
    override=json.loads(Path(path).read_text())
    c=json.loads(Path(override['base_config']).read_text())
    c.update(override)
    return c


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def fingerprint(c):
    h=hashlib.sha256(json.dumps(c,sort_keys=True).encode())
    for p in sorted(Path(__file__).parent.glob('*.py')):
        h.update(p.name.encode());h.update(p.read_bytes())
    dependencies=['protocol27.py','protocol27_sim.py','radar.py','executor.py','teachers.py']
    for name in dependencies:h.update((Path(__file__).parent.parent/'waypoint'/name).read_bytes())
    for p in [Path(c['app'])/'config/rules.json',Path(c['baseline']),*(Path(p) for p in c['opponents'].values())]:h.update(p.read_bytes())
    return h.hexdigest()


def actor(connection,c,index,start_count):
    env=None;count=start_count
    def reset():
        nonlocal count
        serial=count*c['workers']+index
        opponent=c['train_opponents'][(serial//2)%len(c['train_opponents'])]
        side=('red','blue')[serial%2]
        seed=c['train_seed_start']+serial
        count+=1
        return env.reset(seed,side,opponent)
    try:
        env=CoordinateEnv(c,index)
        connection.send({'ok':True,'value':reset()})
        while True:
            op,payload=connection.recv()
            if op=='close':break
            if op!='step':raise ValueError(op)
            result=env.step(payload)
            if result['done']:
                terminal=result
                result={**terminal,**reset()}
            result['episode_count']=count
            connection.send({'ok':True,'value':result})
    except EOFError:pass
    except BaseException:
        try:connection.send({'ok':False,'error':traceback.format_exc()})
        except (BrokenPipeError,EOFError):pass
    finally:
        if env is not None:env.close()
        connection.close()


class Parallel:
    def __init__(self,c,counts=None):
        self.processes=[];self.pipes=[]
        ctx=mp.get_context('spawn');counts=counts or [0]*c['workers']
        try:
            for i in range(c['workers']):
                parent,child=ctx.Pipe()
                p=ctx.Process(target=actor,args=(child,c,i,counts[i]),daemon=True)
                p.start();child.close();self.pipes.append(parent);self.processes.append(p)
            self.initial=self.receive()
        except BaseException:self.close();raise

    def receive(self):
        values=[]
        for p in self.pipes:
            if not p.poll(180):raise TimeoutError('continuous environment worker timed out')
            result=p.recv()
            if not result['ok']:raise RuntimeError(result['error'])
            values.append(result['value'])
        return values

    def step(self,goals):
        for p,g in zip(self.pipes,goals):p.send(('step',g))
        return self.receive()

    def close(self):
        for p in self.pipes:
            try:p.send(('close',None))
            except (BrokenPipeError,EOFError,OSError):pass
        for p in self.processes:
            p.join(timeout=3)
            if p.is_alive():p.terminate();p.join(timeout=3)
        for p in self.pipes:p.close()


def stack(rows,key):return np.stack([r[key] for r in rows]).astype(np.float32)
