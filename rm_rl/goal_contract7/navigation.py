"""Public-map route hints. These are hypotheses, not physical reachability proof."""
import hashlib
import heapq
import json
import math
import numpy as np
from rm_rl.specialist7.boundary import DestinationGuard

_GRIDS = {}


class Planner:
    def __init__(self, geometry, side='red', body=2772, spacing=.4):
        self.guard=geometry; self.safe=DestinationGuard(geometry); self.spacing=spacing
        # 2772 has no received folding command here: route around low tunnel roofs.
        for wall in geometry.arena['obstacles']:
            if '_tunnel_roof' not in wall.get('id',''):continue
            angle=wall.get('rotation',0.)
            self.safe.boxes.append((wall['x']+wall['w']/2,wall['y']+wall['h']/2,
                wall['w']/2+self.safe.margin,wall['h']/2+self.safe.margin,math.cos(angle),math.sin(angle)))
        # Canonical coordinates, but side and full public geometry remain in the key.
        self.key=hashlib.sha256(json.dumps(dict(arena=geometry.arena,side=side,body=body,
            spacing=spacing,margin=self.safe.margin,step=.20,version=3),sort_keys=True).encode()).hexdigest()
        if self.key not in _GRIDS:
            points=np.array([(x,y) for x in np.arange(.6,27.5,spacing) for y in np.arange(.6,14.5,spacing)],float)
            points=points[[self.safe.valid(p) for p in points]]
            _GRIDS[self.key]=(points,{tuple(np.round(p,5)):i for i,p in enumerate(points)}, {})
        self.points,self.index,self.edges=_GRIDS[self.key]; self.cached=None

    def segment(self,a,b,escape=False):
        """Footprint wall check and declared 20cm step envelope; native motion decides."""
        delta=np.asarray(b)-a;length=np.linalg.norm(delta)
        side=np.array([-delta[1],delta[0]])/max(length,1e-8)*.36
        points=np.linspace(a,b,max(2,int(length/.10)+2)); h=None
        for i,p in enumerate(points):
            if not self.safe.valid(p):
                if not escape or i==len(points)-1 or self.safe.valid(a):return False
                # An inflated origin may escape, never cross a bare wall.
                if not self.guard.valid(p):
                    from rm_rl.continuous.control import MapGuard
                    if not MapGuard(self.guard.arena,margin=.12).valid(p):return False
            nh=np.array([self.guard.height(p+offset) for offset in (np.zeros(2),side,-side)])
            if h is not None and np.abs(nh-h).max()>.20001:return False
            if nh.max()-nh.min()>.13001:return False
            h=nh
        return True

    def nearest(self,p):
        order=np.argsort(((self.points-np.asarray(p))**2).sum(1))[:24]
        return next((int(i) for i in order if math.dist(p,self.points[i])<1.6 and self.segment(p,self.points[i],True)),None)

    def route(self,a,b):
        a=np.asarray(a,float);b=np.asarray(b,float)
        if self.segment(a,b):return [a,b]
        start=self.nearest(a);end=self.nearest(b)
        if start is None or end is None:return None
        queue=[(0.,start)];cost={start:0.};prev={};seen=set()
        while queue:
            _,i=heapq.heappop(queue)
            if i in seen:continue
            seen.add(i)
            if i==end:break
            if i not in self.edges:
                p=self.points[i];ns=[]
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        if dx==dy==0:continue
                        j=self.index.get(tuple(np.round(p+np.array([dx,dy])*self.spacing,5)))
                        if j is not None and self.segment(p,self.points[j]):ns.append(j)
                self.edges[i]=ns
            for j in self.edges[i]:
                nc=cost[i]+math.dist(self.points[i],self.points[j])
                if nc<cost.get(j,float('inf')):
                    cost[j]=nc;prev[j]=i;heapq.heappush(queue,(nc+math.dist(self.points[j],self.points[end]),j))
        if end not in seen:return None
        indices=[end]
        while indices[-1]!=start:indices.append(prev[indices[-1]])
        result=[a]+[self.points[i] for i in reversed(indices)]+[b]
        self.cached=result[1:];return result

    def waypoint(self,a,b,lookahead=1.4):
        route=self.route(a,b)
        if route is None:return None
        chosen=route[1]
        for p in route[1:]:
            if math.dist(a,p)>lookahead:break
            if self.segment(a,p,True):chosen=p
        return np.asarray(chosen,np.float32)
