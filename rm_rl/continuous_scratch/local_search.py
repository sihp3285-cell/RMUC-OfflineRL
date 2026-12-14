"""Local turret search using own gimbal angle and local visual detections only."""
import math


def search_when_unobserved(robot, enemies, shot, rate, dt=.1):
    if rate<=0 or any(e.get('alive') and e.get('targetable',True) and not e.get('invulnerable') for e in enemies):
        return shot,False
    aim=(robot['aim']+rate*dt+math.pi)%(2*math.pi)-math.pi
    return {**shot,'aim':aim,'pitch':.04,'fire':False},True
