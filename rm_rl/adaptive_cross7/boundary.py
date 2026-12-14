"""Geometry protection without a task teacher taking over the learned action."""
from rm_rl.specialist7.boundary import Boundary as Original
from rm_rl.continuous_scratch.boundary import localization


class Boundary(Original):
    def __init__(self,c,task):super().__init__(c['hysteresis'],c['boundary']);self.task=task

    def apply(self,features,proposed,now,guard):
        result=super().apply(features,proposed,now,guard)
        self.last.update(task_override=False,route_hint=False,task_failed=self.task.phase=='failed',route_unavailable=False)
        p=localization(features)
        if p is None or result is None:return None
        if self.task.planner.route(p,result) is None:
            self.last['route_unavailable']=True;return None
        return result
