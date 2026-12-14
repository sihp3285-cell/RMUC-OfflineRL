"""Read-only tracing of the candidate's actual SDK navigation calls.
The SDK helper is intercepted only while this candidate navigate call executes;
its inputs, outputs, graph and pathfinding are unchanged.
"""
import math
from .execution_probe import install as install_execution


def install(candidate, variant):
    if variant != 'observe': raise ValueError('navigation probe is observation only')
    install_execution(candidate, variant)
    module=candidate.module
    navigate=module.navigate
    namespace=navigate.__globals__
    candidate.navigation_debug=None

    def traced(robot, goal, arena):
        if int(robot['slot'])!=7:return navigate(robot,goal,arena)
        chosen=[]
        square=namespace['_square_to_bumps']
        def observe_square(r,target,a,*args,**kwargs):
            result=square(r,target,a,*args,**kwargs)
            chosen.append(dict(target=list(target),move=list(result),held_heading=getattr(result,'heading',None)))
            return result
        namespace['_square_to_bumps']=observe_square
        try:result=navigate(robot,goal,arena)
        finally:namespace['_square_to_bumps']=square
        nearby=[]
        for box in arena.get('obstacles',[]):
            cx,cy=box['x']+box['w']/2,box['y']+box['h']/2;angle=box.get('rotation',0)
            dx,dy=robot['x']-cx,robot['y']-cy
            ux=dx*math.cos(angle)+dy*math.sin(angle);uy=-dx*math.sin(angle)+dy*math.cos(angle)
            gap=math.hypot(max(0,abs(ux)-box['w']/2),max(0,abs(uy)-box['h']/2))
            if gap<1.:nearby.append(dict(id=box.get('id'),kind=box.get('kind'),distance_to_box=gap,box=box))
        candidate.navigation_debug=dict(route=chosen,navigation_move=list(result),robot=dict(robot),nearby_obstacles=nearby)
        return result
    module.navigate=traced
    drive=module.drive
    def observed_drive(robot,goal,obs,memory,tolerance=.35):
        if int(robot['slot'])==7:candidate.navigation_debug=None
        result=drive(robot,goal,obs,memory,tolerance)
        if int(robot['slot'])==7 and candidate.navigation_debug is not None:
            candidate.navigation_debug['nearby_robots']=[{k:r.get(k) for k in ('slot','team','x','y','radius','alive','role')}
                for r in obs['robots'] if (r.get('team'),r.get('slot'))!=(robot.get('team'),robot.get('slot')) and r.get('alive') and math.hypot(r['x']-robot['x'],r['y']-robot['y'])<1.5]
            candidate.execution_debug['navigation']=candidate.navigation_debug
        return result
    module.drive=observed_drive
