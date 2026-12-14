import multiprocessing as mp
import traceback
from .env import make_env


def course_for(c,index):
    courses=c.get('train_courses',('near','mid','far') if c['kind']=='recovery' else ('retreat','turn','reacquire'))
    if not courses:raise ValueError('At least one qualified training course required')
    return courses[index%len(courses)]


def worker(pipe,c,index,count):
    env=None
    def reset():
        nonlocal count
        serial=count*c['workers']+index;count+=1
        env.course=course_for(c,serial)
        row=env.reset(c['train_seed_start']+100000+serial,('red','blue')[(count+index)%2]);row['episode_count']=count
        return row
    try:
        env=make_env(c,c['kind'],course_for(c,index))
        pipe.send(dict(ok=True,value=reset()))
        while True:
            operation,payload=pipe.recv()
            if operation=='close':break
            row=env.step(payload)
            if row['done']:
                row.update(terminal_obs=row['obs'],terminal_privileged=row['privileged'],terminal_reset=row['rnn_reset'])
                row.update(reset())
            row['episode_count']=count;pipe.send(dict(ok=True,value=row))
    except EOFError:pass
    except BaseException:
        try:pipe.send(dict(ok=False,error=traceback.format_exc()))
        except (OSError,EOFError):pass
    finally:
        if env is not None:env.close()
        pipe.close()


class Parallel:
    def __init__(self,c,counts=None):
        ctx=mp.get_context('spawn');self.pipes=[];self.processes=[]
        try:
            for i,n in enumerate(counts or [0]*c['workers']):
                a,b=ctx.Pipe();p=ctx.Process(target=worker,args=(b,c,i,n),daemon=True);p.start();b.close();self.pipes.append(a);self.processes.append(p)
            self.initial=self.receive()
        except BaseException:self.close();raise
    def receive(self):
        rows=[]
        for p in self.pipes:
            if not p.poll(240):raise TimeoutError('Recovery pilot worker timeout')
            r=p.recv()
            if not r['ok']:raise RuntimeError(r['error'])
            rows.append(r['value'])
        return rows
    def step(self,goals):
        for p,g in zip(self.pipes,goals):p.send(('step',g))
        return self.receive()
    def close(self):
        for p in self.pipes:
            try:p.send(('close',None))
            except (OSError,EOFError):pass
        for p in self.processes:
            p.join(3)
            if p.is_alive():p.terminate();p.join(3)
        for p in self.pipes:p.close()
