import math
import numpy as np
from rm_rl.goal_contract7.boundary import Boundary as Original
from rm_rl.continuous_scratch.boundary import localization


class Boundary(Original):
    """Coordinate-only local escape after persistent route rejection.

    At most two finite local attempts per unresolved request region. No route
    guarantee is invented and no body/physics/posture flag is changed.
    """
    def __init__(self,c,task,enabled=False):
        super().__init__(c,task);self.enabled=enabled;self.blocked_since=None;self.anchor=None
        self.escape_goal=None;self.escape_since=None;self.attempts=0;self.visited=[];self.task_kind=task.kind

    def _exit(self, p, now, proposed=None):
        task = self.task
        folded = getattr(self, "folded_2773", False)
        if (p is None or not (folded or getattr(self, "active_2773", False))
                or task.kind not in ("chase", "recovery") or task.inside
                or now >= task.start + task.budget
                or not (self.last.get("route_unavailable") or task.failure == "no_net_progress")):
            return None
        target = task.goal if task.kind == "recovery" else proposed
        if target is None or not np.isfinite(target).all():
            return None
        if not hasattr(task, "exit_anchor") or math.dist(task.exit_anchor, p) > 2.:
            task.exit_anchor = np.asarray(p).copy()
            task.exit_start = now
        if now - task.exit_start >= 12:
            self.last["local_replan_exhausted"] = True
            return None
        goal = task.planner.folded_exit(p, target) if folded else None
        used_fold = goal is not None
        if goal is None:
            goal = task.planner.edge_exit(p)
        if goal is None:
            return None
        if task.phase == "failed":
            task.phase, task.failure, task.last_progress = "transit", None, now
            task.replans += 1
        self.filter.current = goal.copy()
        self.filter.pending = None
        self.last.update(local_replan=True, folded_exit=used_fold, edge_exit=not used_fold, local_replan_goal=goal.tolist())
        return goal

    def apply(self,obs,proposed,now,guard):
        goal=super().apply(obs,proposed,now,guard)
        self.last.update(local_replan=False,local_replan_exhausted=False)
        if goal is None and getattr(self, "active_2773", False):
            exit_goal = self._exit(localization(obs), now, proposed)
            if exit_goal is not None:
                return exit_goal
        if not self.enabled:return goal
        p=localization(obs)
        if self.task_kind!=self.task.kind:
            self.blocked_since=None;self.anchor=None;self.escape_goal=None;self.attempts=0;self.visited=[];self.task_kind=self.task.kind
        if p is None or self.task.phase=='failed':return goal
        rejected=bool(self.last.get('route_unavailable'))
        if not rejected:
            self.blocked_since=None;self.escape_goal=None;self.attempts=0;self.visited=[];return goal
        if self.blocked_since is None:self.blocked_since=now;self.anchor=np.asarray(proposed,float).copy()
        if self.escape_goal is not None:
            if math.dist(p,self.escape_goal)<.25 or now-self.escape_since>=4.:
                self.visited.append(self.escape_goal.copy());self.escape_goal=None
        if now-self.blocked_since<3.:return goal
        if now-self.blocked_since>=15. or self.attempts>=2 and self.escape_goal is None:
            self.last['local_replan_exhausted']=True;self.last['failure']='bounded_local_replan_exhausted';return goal
        if self.escape_goal is None:
            planner=self.task.planner;distance=np.linalg.norm(planner.points-np.asarray(p),axis=1)
            ids=np.flatnonzero((distance>=.55)&(distance<=1.2));choices=[]
            ids=sorted(ids,key=lambda i:(math.dist(planner.points[i],self.anchor),distance[i]))[:24]
            candidates=[planner.points[i] for i in ids]
            # Fine local samples connect narrow legal strips missed by the
            # 40cm global grid. Each segment keeps the same footprint/step test.
            candidates.extend(np.asarray(p)+radius*np.array([math.cos(a),math.sin(a)])
                for radius in (.55,.7,.85) for a in np.linspace(0,2*math.pi,48,endpoint=False))
            for candidate in candidates:
                if not planner.safe.valid(candidate):continue
                if any(math.dist(candidate,v)<.4 for v in self.visited):continue
                route=planner.route(p,candidate)
                if route is None:continue
                length=sum(math.dist(a,b) for a,b in zip(route[:-1],route[1:]))
                if length<=2.:choices.append((math.dist(candidate,self.anchor)+.2*length,candidate))
            self.attempts+=1
            if choices:self.escape_goal=np.asarray(min(choices,key=lambda x:x[0])[1],np.float32);self.escape_since=now
            else:self.last['local_replan_exhausted']=True;self.last['failure']='no_publicly_feasible_local_escape'
        if self.escape_goal is not None:
            if not self.task.planner.safe.valid(self.escape_goal):raise AssertionError('Unsafe escape endpoint')
            self.filter.current=self.escape_goal.copy();self.filter.pending=None
            self.last.update(local_replan=True,local_replan_attempt=self.attempts,local_replan_goal=self.escape_goal.tolist())
            return self.escape_goal.copy()
        return goal
