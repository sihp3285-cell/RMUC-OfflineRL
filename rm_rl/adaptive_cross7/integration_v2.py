"""Selected support composition plus an independently trained pursuit expert."""
from .support_v2 import Controller as Support


class Controller(Support):
    def __init__(self,c,handoff=False,cross_checkpoint=None):
        super().__init__(c,handoff=handoff,cross_checkpoint=cross_checkpoint)

    def cross_action(self,env,obs,now,p,engaged,goal,driver):
        from .mission_runtime_v2 import cross_action_v2
        return cross_action_v2(self,env,obs,now,p,engaged,goal,driver)

    def audit(self):
        return {**super().audit(),'cross_task':self.cross_task.audit() if self.cross_task is not None else None}

    def predict(self,env,row,defense_goal=None):
        goal=super().predict(env,row,defense_goal)
        if self.cross_task is not None and self.mode!='chase':
            self.events.append(dict(time=float(env.frame['time']),kind='cross_interrupted',reason=self.mode))
            self.cross_task=None;self.cross_hidden.zero_();self.cross_cooldown=float(env.frame['time'])+15.
        return goal
