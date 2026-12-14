"""Mode selection uses received HP, received life state and a local clock only."""
from rm_rl.waypoint import protocol27 as protocol


def in_polygon(x,y,polygon):
    inside=False
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:inside=not inside
    return inside


class RecoveryLatch:
    def __init__(self, enter=.4, leave=.8, minimum_s=6., confirm_s=2., return_polygons=None):
        self.enter,self.leave,self.minimum_s,self.confirm_s=enter,leave,minimum_s,confirm_s
        self.active=False;self.since=0.;self.ready_since=None;self.returning=False
        self.return_polygons=return_polygons or [];self.home_since=None

    def update(self, obs, now):
        if protocol.value(obs,'ally.7.alive')==0:
            self.active=False;self.ready_since=None;self.returning=False;self.home_since=None;return False
        hp,mx=(protocol.value(obs,'ally.7.'+k) for k in ('hp','max_hp'))
        if hp is None or not mx:return self.active
        fraction=hp/mx
        if not self.active and fraction<self.enter:
            self.active=True;self.since=now;self.ready_since=None;self.returning=False;self.home_since=None
        if self.active:
            if fraction>=self.leave:
                if self.ready_since is None:self.ready_since=now
                if now-self.since>=self.minimum_s and now-self.ready_since>=self.confirm_s:
                    self.returning=True
                    if not self.return_polygons:self.active=False;self.ready_since=None
            else:
                self.ready_since=None
                if fraction<self.enter:self.returning=False;self.home_since=None
            if self.returning and self.return_polygons:
                x,y=(protocol.value(obs,'ally.7.'+k) for k in ('x','y'))
                at_home=x is not None and y is not None and any(in_polygon(x,y,p) for p in self.return_polygons)
                if at_home:
                    if self.home_since is None:self.home_since=now
                    if now-self.home_since>=self.confirm_s:self.active=False;self.returning=False
                else:self.home_since=None
        return self.active
