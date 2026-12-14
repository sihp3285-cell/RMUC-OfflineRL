import math
import numpy as np
import torch
from rm_rl.waypoint.protocol27 import value
from rm_rl.continuous_scratch.model import decode
from .support import enemies
from .mission_v2 import PursuitTaskV2

def cross_action_v2(policy,env,obs,now,p,engaged,goal,driver):
    task=policy.cross_task
    if task is None:
        hp,mx,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
        danger=any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary'))
        candidates=[(slot,q) for slot,q in enemies(obs) if q[0]>=17. and math.dist(p,q)>6.2]
        if danger or engaged or now<max(policy.cross_cooldown,25.) or p[0]<8. or hp is None or not mx or hp/mx<.8 or ammo is None or ammo<150 or not candidates:return goal,driver
        outpost=env.guard.arena['outposts']['blue']
        if (value(obs,'enemy.outpost_hp') or 0)>0 and math.dist(p,outpost)<=7.:return goal,driver
        # Received health and travel cost distinguish a finishable retreating
        # target from a healthy front defender; no opponent-name/seed dispatch.
        slots=tuple(slot for slot,_ in sorted(candidates,key=lambda z:math.dist(p,z[1])+.02*(value(obs,f'enemy.{z[0]}.hp') or 400.)))
        from .navigation import CrossPlanner
        if not hasattr(policy,'cross_planner'):policy.cross_planner=CrossPlanner(env.guard,env.side,policy.c['lineup']['7'])
        task=PursuitTaskV2(policy.cross_planner,now,obs,slots,budget=100.);task.update(obs,now)
        if slots and task.target!=slots[0]:
            task.target=slots[0];task.last_update=None;task.initial_target_hp=None;task.update(obs,now)
        if not task.route_available or task.goal is None:return goal,driver
        # Geometry is necessary, not a claim that every runtime route is proven.
        if task.planner.route(task.goal,p) is None:return goal,driver
        policy.cross_task=task;policy.cross_hidden.zero_();policy.cross_since=now
        policy.events.append(dict(time=now,kind='cross_started',target=task.target,goal=task.goal.tolist()))
    task.update(obs,now)
    if task.phase in ('complete','failed'):
        policy.events.append(dict(time=now,kind='cross_'+task.phase,reason=task.failure,stage=task.stage))
        # The old chase has shadowed every received observation during this
        # mission, so retain that up-to-date state rather than re-warm/reset it.
        policy.cross_task=None;policy.cross_cooldown=now+15.;return goal,driver
    if any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary')):task.withdraw(now,'received_home_threat')
    inp=np.concatenate([obs,task.vector()]).astype(np.float32)
    with torch.no_grad():dist,_,policy.cross_hidden=policy.cross_model(torch.from_numpy(inp)[None,None],policy.cross_hidden)
    # The command boundary must audit the same task as the actor.
    from .boundary import Boundary
    from .navigation import install_cross_executor
    if not isinstance(env.command,Boundary):
        previous=env.command;env.command=Boundary(policy.c,task)
        for name in ('filter','raw','rejected','previous_xy','previous_t'):setattr(env.command,name,getattr(previous,name))
    env.command.task=task;install_cross_executor(env)
    return decode(dist.mean[0,0].numpy(),inp),'cross_network_'+task.stage
