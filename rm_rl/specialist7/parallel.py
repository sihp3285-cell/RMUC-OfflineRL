"""Resumable seed counters; terminal bootstrap data never uses a reset world."""
import multiprocessing as mp
import traceback
from .tasks import RecoveryEnv


def worker(pipe,c,index,count,stage,offset):
    from .defense import DefenseEnv
    env=DefenseEnv(c) if stage=='defense' else RecoveryEnv(c,stage)
    def reset():
        nonlocal count
        serial=count*c['workers']+index;count+=1
        row=env.reset(c['train_seed_start']+offset+serial,('red','blue')[(count+index)%2]);row['episode_count']=count
        return row
    try:
        pipe.send(dict(ok=True,value=reset()))
        while True:
            op,payload=pipe.recv()
            if op=='close':break
            row=env.step(payload)
            if row['done']:
                row['terminal_obs']=row['obs'];row['terminal_privileged']=row['privileged'];row['terminal_reset']=row['rnn_reset']
                row.update(reset())
            row['episode_count']=count;pipe.send(dict(ok=True,value=row))
    except EOFError:pass
    except BaseException:
        try:pipe.send(dict(ok=False,error=traceback.format_exc()))
        except (OSError,EOFError):pass
    finally:env.close();pipe.close()


class Parallel:
    def __init__(self,c,stage,offset,counts=None):
        ctx=mp.get_context('spawn');self.pipes=[];self.processes=[];counts=counts or [0]*c['workers']
        try:
            for i in range(c['workers']):
                a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,c,i,counts[i],stage,offset),daemon=True)
                p.start();b.close();self.pipes.append(a);self.processes.append(p)
            self.initial=self.receive()
        except BaseException:self.close();raise

    def receive(self):
        rows=[]
        for p in self.pipes:
            if not p.poll(240):raise TimeoutError('Specialist worker initialization/step timeout')
            row=p.recv()
            if not row['ok']:raise RuntimeError(row['error'])
            rows.append(row['value'])
        return rows

    def step(self,goals):
        for p,g in zip(self.pipes,goals):p.send(('step',g))
        return self.receive()

    def close(self):
        for p in self.pipes:
            try:p.send(('close',None))
            except (OSError,EOFError):pass
        for p in self.processes:
            p.join(timeout=3)
            if p.is_alive():p.terminate();p.join(timeout=3)
        for p in self.pipes:p.close()
