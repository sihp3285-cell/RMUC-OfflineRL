"""Continuous random starts and clear local corridors; no tactical waypoint list."""
import math
import numpy as np
from rm_rl.continuous.control import MapGuard


class Geometry(MapGuard):
    def __init__(self,arena):
        super().__init__(arena,margin=.40)
        from sdk import _terrain_surface,point_in_polygon
        self.surface=_terrain_surface;self.contains=point_in_polygon

    def height(self,p):
        x,y=p;h=0.
        for t in self.arena['terrain']:
            if t['x']<=x<=t['x']+t['w'] and t['y']<=y<=t['y']+t['h'] and self.contains(x,y,t['polygon']):
                h=max(h,self.surface(t,x,y))
        return h

    def drill_valid(self,p):
        if not self.valid(p):return False
        # Early exercises avoid healing areas so that standing in regeneration
        # cannot substitute for completing the spatial exercise.
        return all(math.dist(p,(z['x'],z['y']))>z.get('radius',1.)+.8 for z in self.arena['zones']
                   if z['kind'] in ('supply','base'))

    def clear(self,a,b):
        n=max(2,int(math.dist(a,b)/.2)+1)
        h=None
        for p in np.linspace(a,b,n):
            if not self.drill_valid(p):return False
            nh=self.height(p)
            if h is not None and abs(nh-h)>.035:return False
            h=nh
        return True

    def pair(self,rng):
        for _ in range(3000):
            ego=rng.uniform([1.,1.],[27.,14.])
            if not self.drill_valid(ego):continue
            angle=rng.uniform(-math.pi,math.pi);distance=rng.uniform(5.,9.)
            target=ego+distance*np.array([math.cos(angle),math.sin(angle)])
            if self.clear(ego,target):return ego,target
        raise RuntimeError('could not generate a clear random exercise corridor')

    def next_target(self,position,ego,rng):
        away=math.atan2(position[1]-ego[1],position[0]-ego[0])
        for i in range(100):
            angle=away+rng.uniform(-1.3,1.3) if i<40 else rng.uniform(-math.pi,math.pi)
            p=np.array(position)+rng.uniform(1.5,4.)*np.array([math.cos(angle),math.sin(angle)])
            if self.clear(position,p):return p
        return np.array(position,dtype=np.float64)
