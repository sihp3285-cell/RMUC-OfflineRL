"""Isolated candidate supervision, with every intervention reported separately."""
import math
import numpy as np
from rm_rl.specialist7.boundary import Boundary as Original
from rm_rl.continuous_scratch.boundary import localization


class Boundary(Original):
    def __init__(self,c,task):
        super().__init__(c['hysteresis'],c['boundary']);self.task=task

    def apply(self,features,proposed,now,guard):
        result=super().apply(features,proposed,now,guard)
        self.last.update(task_override=False,route_hint=False,task_failed=False)
        origin=localization(features);task=self.task
        if origin is None:return None
        requested=result
        if task.phase=='failed':
            self.last['task_failed']=True
            # A bounded local safe hold; the caller records failure/replans explicitly.
            requested=origin if task.planner.safe.valid(origin) else task.planner.waypoint(origin,task.goal) if task.goal is not None else None
        elif task.kind=='recovery' and task.inside and task.phase!='complete':
            requested=task.goal;self.last['task_override']=True
        elif now-task.last_progress>=6. and task.goal is not None:
            requested=task.goal;self.last['task_override']=True
        if requested is not None:
            route=task.planner.route(origin,requested)
            if route is not None:
                result=np.asarray(requested,np.float32)
            else:
                self.last['route_unavailable']=True;result=None
        else:result=None
        if result is not None:
            if not task.planner.safe.valid(result):raise AssertionError('Unsafe candidate waypoint')
            self.filter.current=np.asarray(result,np.float32);self.filter.pending=None
        return result
