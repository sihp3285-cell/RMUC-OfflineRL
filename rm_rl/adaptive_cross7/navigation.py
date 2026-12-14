"""Candidate task-only native-rate following of public-map polylines."""
import math
import numpy as np
from rm_rl.waypoint.radar import canonical_xy
from rm_rl.goal_contract7.navigation import Planner


class CrossPlanner(Planner):
    """Match the SDK13cm footprint envelope rather than assuming20cm ledges."""
    def __init__(self,geometry,side='red',body=2772,spacing=.4):
        super().__init__(geometry,side,str(body)+'-step13-v4',spacing)
        self.safe.margin=.7

    def segment(self,a,b,escape=False):
        delta=np.asarray(b)-a;length=np.linalg.norm(delta);side=np.array([-delta[1],delta[0]])/max(length,1e-8)*.36
        previous=None
        for p in np.linspace(a,b,max(2,int(length/.10)+2)):
            heights=np.array([self.guard.height(p+offset) for offset in (np.zeros(2),side,-side)])
            if previous is not None and np.abs(heights-previous).max()>.13001:return False
            previous=heights
        return super().segment(a,b,escape)


def install_cross_executor(env):
    if getattr(env,'cross_executor_installed',False):return
    env.cross_executor_installed=True
    module=env.executor.module;original=module.drive;state={}
    def drive(robot,goal,obs,memory,tolerance=.35):
        from .mission import PursuitTask
        if robot['team']!=env.side or int(robot['slot'])!=7 or goal is None or not isinstance(getattr(env.command,'task',None),PursuitTask):
            return original(robot,goal,obs,memory,tolerance)
        origin=np.array(canonical_xy(robot['x'],robot['y'],env.side));target=np.array(canonical_xy(*goal,env.side))
        planner=env.command.task.planner
        distance=math.dist(origin,target);speed=math.hypot(robot['vx'],robot['vy'])
        if distance<=.1 or speed>.35 and distance<.35+speed*speed/6:return {'move':(0.,0.)}
        if 'target' not in state or math.dist(target,state['target'])>.6 or 'route' not in state:
            route=planner.route(origin,target)
            if route is None:return original(robot,goal,obs,memory,tolerance)
            state.update(target=target.copy(),route=route[1:],index=0)
        route=state['route'];index=state['index']
        # A moving chassis can pass a vertex without ever entering its small
        # arrival disc. Advance to a visible nearest future vertex, not backtrack.
        nearest=min(range(index,len(route)),key=lambda j:math.dist(origin,route[j]))
        if nearest>index and planner.segment(origin,route[nearest],True):index=nearest
        while index<len(route)-1 and math.dist(origin,route[index])<.5:index+=1
        state['index']=index;point=route[index]
        for candidate in route[index:]:
            if math.dist(origin,candidate)>2.4:continue
            if planner.segment(origin,candidate,True):point=candidate
        if math.dist(origin,point)>3.5:
            route=planner.route(origin,target)
            if route is not None:state.update(route=route[1:],index=0);point=route[1]
        from sdk import _square_to_bumps
        physical=canonical_xy(*point,env.side);move=_square_to_bumps(robot,physical,obs['arena'])
        fields=module.unstick(robot,move,memory.setdefault('_cross_route',{}),obs['time'])
        on_bumps=any(t['kind']=='bumps' and t['x']-.25<=robot['x']<=t['x']+t['w']+.25 and t['y']-.25<=robot['y']<=t['y']+t['h']+.25 for t in obs['arena']['terrain'])
        magnitude=math.hypot(*fields.get('move',(0,0)))
        if not on_bumps and magnitude>.65:fields['move']=tuple(v*.65/magnitude for v in fields['move'])
        if speed<.3 and math.hypot(*fields.get('move',(0,0)))>.2:fields['power']=200
        env.execution_counts['cross_polyline_following']+=1
        env.cross_navigation_audit=dict(time=obs['time'],origin=origin.tolist(),target=target.tolist(),point=np.asarray(point).tolist(),index=index,
            speed=speed,heading=robot.get('heading'),move=list(fields.get('move',(0,0))))
        return fields
    module.drive=drive
