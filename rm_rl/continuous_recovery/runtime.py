"""Spawned Arena workers, explicit time-limit bootstrap, bounded shutdown."""
import math
import multiprocessing as mp
import traceback
import numpy as np
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.continuous_tasks.common import setup
from scripts.arena.diagnose_chase7 import ChaseEnv
from .env import Env


def chase_layout(guard,seed):
    rng=np.random.default_rng(seed);family=('turning','occlusion','reacquire')[seed%3]
    for _ in range(30000):
        start=rng.uniform([1.,1.],[27.,14.]);angle=rng.uniform(-math.pi,math.pi)
        target=start+rng.uniform(7.5,12.)*np.array([math.cos(angle),math.sin(angle)])
        if not guard.drill_valid(start) or not guard.drill_valid(target):continue
        if guard.height(start)>.05 or guard.height(target)>.05:continue
        clear=guard.clear(start,target)
        if (family=='occlusion' and not clear) or (family!='occlusion' and clear):break
    else:raise RuntimeError('No chase layout')
    route=[];p=target.copy()
    for _ in range(8):
        q=Geometry.next_target(guard,p,start,rng)
        if math.dist(p,q)<.8:q=target.copy()
        route.append(q.tolist());p=q
    return dict(seed=seed,family=family,pair=[start.tolist(),target.tolist()],route=route)


def create_env(c,stage,seed):
    if stage!='chase':return Env(c,stage)
    setup(c)
    from rmuc_arena.engine import arena_map
    guard=Geometry(arena_map('rmuc2027'))
    return ChaseEnv(c,chase_layout(guard,seed))


def normalize(row,env,stage,reset=False):
    if stage=='chase':
        row.update(rnn_reset=bool(reset or localization(row['obs']) is None),use_recovery=True,time=float(env.frame['time']))
        if 'decision_active' not in row:row['decision_active']=localization(row['obs']) is not None
    return row


def worker(pipe,c,index,count,stage,offset):
    env=None
    def reset():
        nonlocal count,env
        serial=count*c['workers']+index;count+=1
        seed=c['train_seed_start']+offset+serial
        side=('red','blue')[(serial//c['workers']+index)%2]
        if stage=='chase' or env is None:
            if env is not None:env.close()
            env=create_env(c,stage,seed)
        row=env.reset(seed,side,'combat') if stage=='chase' else env.reset(seed,side)
        return normalize(row,env,stage,True)
    try:
        pipe.send(dict(ok=True,value=reset()))
        while True:
            op,payload=pipe.recv()
            if op=='close':break
            if op!='step':raise ValueError(op)
            result=normalize(env.step(payload),env,stage)
            if result['done']:
                active=result['decision_active']
                result['terminal_obs']=result['obs'];result['terminal_privileged']=result['privileged']
                result.update(reset());result['decision_active']=active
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
    def __init__(self,c,stage,offset=0,counts=None):
        ctx=mp.get_context('spawn');self.pipes=[];self.processes=[]
        counts=counts or [0]*c['workers']
        try:
            for i in range(c['workers']):
                a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,c,i,counts[i],stage,offset),daemon=True)
                p.start();b.close();self.pipes.append(a);self.processes.append(p)
            self.initial=self.receive()
        except BaseException:self.close();raise

    def receive(self):
        rows=[]
        for pipe in self.pipes:
            if not pipe.poll(180):raise TimeoutError('Recovery worker timed out')
            result=pipe.recv()
            if not result['ok']:raise RuntimeError(result['error'])
            rows.append(result['value'])
        return rows

    def step(self,goals):
        for pipe,goal in zip(self.pipes,goals):pipe.send(('step',goal))
        return self.receive()

    def close(self):
        for pipe in self.pipes:
            try:pipe.send(('close',None))
            except (OSError,EOFError):pass
        for p in self.processes:
            p.join(timeout=3)
            if p.is_alive():p.terminate();p.join(timeout=3)
        for pipe in self.pipes:pipe.close()
