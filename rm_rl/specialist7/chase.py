"""Frozen chase retention test with native execution and one target life."""
from .env import Env
from rm_rl.continuous.env import sentry


class ChaseEnv(Env):
    def reset(self,seed,side):
        row=super().reset(seed,side,'skills',family='chase',horizon=60,opponent='trident',teammate=self.c['baseline'])
        self.own_instant_revives=sentry(self.frame,side).get('instant_revives',0);self.kill_success=False;self.own_death=False
        return row

    def step(self,goal,trace=False):
        row=super().step(goal,trace)
        own=sentry(self.frame,self.side);target=sentry(self.frame,self.other)
        self.kill_success=not target['alive']
        self.own_death=not own['alive'] or own.get('instant_revives',0)>self.own_instant_revives or self.audit.stats['deaths']>0
        if self.kill_success or self.own_death:
            row.update(done=True,terminated=True,truncated=False,episode=self.summary())
        return row

    def summary(self):
        m=super().summary();m.update(kill_success=getattr(self,'kill_success',False),own_death=getattr(self,'own_death',False));return m
