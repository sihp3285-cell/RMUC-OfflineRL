"""Evaluator-only defense and response metrics; never feeds a policy."""
import math
import numpy as np

HOME=((10.8,7.5),(11.13,10.64),(11.71,12.08))
ENEMY=(17.2,7.5)


def near(point,anchors,radius):
    return point is not None and any(math.dist(point,a)<=radius for a in anchors)


def contract():
    return dict(enemy_control='Opponent controller with full or temporary control; own not-full alone is not a capture.',
        recovery='Time from opponent-control onset until own full OR temporary control; unresolved durations reported separately.',
        threat='Enemy ground robot alive within 4 m of one of three home anchors OR enemy control of own outpost.',
        response='From threat onset to live sentry issuing a home-anchor goal (within 1 m); pre-existing home goal recorded separately.',
        arrival='Live sentry within 0.8 m of a home anchor during a threat episode; unresolved episodes retained.',
        occupancy='Living allied ground robot within 0.8 m of central; position proxy, not proof of control activation.',
        advance='Effective goal within 0.8 m of enemy central while alive; capture during or within 10 s after is association, not causation.',
        time='Fractions normalized by actual episode duration, including early match endings.')


class DefenseAudit:
    def __init__(self):
        self.duration=0.;self.enemy_s=self.enemy_full_s=self.own_full_s=self.own_temp_s=0.
        self.danger_s=self.uncovered_s=0.;self.capture=None;self.captures=[]
        self.threat=None;self.threats=[];self.advance=None;self.advances=[]
        self.last_enemy=None;self.last_danger=False
        self.capture_onsets=[]

    def update(self,t,dt,*,enemy_control,enemy_full,own_full,own_temporary,danger,
               alive,home_goal,home_arrival,covered,advance_goal):
        self.duration=t+dt
        self.enemy_s+=dt*enemy_control;self.enemy_full_s+=dt*enemy_full
        self.own_full_s+=dt*own_full;self.own_temp_s+=dt*own_temporary
        self.danger_s+=dt*danger;self.uncovered_s+=dt*(danger and not covered)
        if enemy_control and self.last_enemy is not True:
            self.capture_onsets.append(t)
            # One recovery episode may contain multiple enemy entries separated
            # by neutral control; don't silently overwrite its start time.
            if self.capture is None:self.capture=dict(start=t,initial=self.last_enemy is None)
        if self.capture is not None and (own_full or own_temporary):
            self.capture.update(end=t,recovered=True,latency=t-self.capture['start'])
            self.captures.append(self.capture);self.capture=None
        if danger and not self.last_danger:
            self.threat=dict(start=t,already_home=bool(alive and home_goal),command_delay=None,arrival_delay=None)
        if self.threat is not None:
            if danger:
                if alive and home_goal and self.threat['command_delay'] is None:self.threat['command_delay']=t-self.threat['start']
                if alive and home_arrival and self.threat['arrival_delay'] is None:self.threat['arrival_delay']=t-self.threat['start']
            else:
                self.threat.update(end=t,censored=False);self.threats.append(self.threat);self.threat=None
        advancing=alive and advance_goal
        if advancing and self.advance is None:self.advance=dict(start=t)
        if not advancing and self.advance is not None:
            self.advance.update(end=t);self.advances.append(self.advance);self.advance=None
        self.last_enemy=enemy_control;self.last_danger=danger

    def finish(self):
        if self.capture is not None:
            self.capture.update(end=self.duration,recovered=False,latency=None)
            self.captures.append(self.capture);self.capture=None
        if self.threat is not None:
            self.threat.update(end=self.duration,censored=True);self.threats.append(self.threat);self.threat=None
        if self.advance is not None:
            self.advance.update(end=self.duration);self.advances.append(self.advance);self.advance=None
        for e in self.advances:
            e['capture_within_or_10s_after']=any(e['start']<=t<=e['end']+10 for t in self.capture_onsets)
        def mean(xs):return float(np.mean(xs)) if xs else None
        eligible=[e for e in self.threats if not e['already_home']]
        responded=[e for e in eligible if e['command_delay'] is not None]
        recovered=[e for e in self.captures if e['recovered']]
        unresolved=[e for e in self.captures if not e['recovered']]
        return dict(enemy_control_s=self.enemy_s,enemy_control_fraction=self.enemy_s/self.duration,
            enemy_full_control_fraction=self.enemy_full_s/self.duration,
            enemy_capture_entries=sum(t>0 for t in self.capture_onsets),initial_enemy_control=bool(self.captures and self.captures[0]['initial']),
            own_full_fraction=self.own_full_s/self.duration,own_temporary_fraction=self.own_temp_s/self.duration,
            control_recovery_episodes=len(self.captures),recovered_episodes=len(recovered),unresolved_recovery_episodes=len(unresolved),
            recovered_mean_s=mean([e['latency'] for e in recovered]),unresolved_recovery_s=sum(e['end']-e['start'] for e in unresolved),
            danger_s=self.danger_s,uncovered_danger_s=self.uncovered_s,
            uncovered_danger_fraction=self.uncovered_s/self.danger_s if self.danger_s else None,
            threat_episodes=len(self.threats),response_eligible_episodes=len(eligible),response_command_episodes=len(responded),
            response_command_rate=len(responded)/len(eligible) if eligible else None,
            response_command_mean_s=mean([e['command_delay'] for e in responded]),
            threat_arrival_episodes=sum(e['arrival_delay'] is not None for e in self.threats),
            threat_arrival_mean_s=mean([e['arrival_delay'] for e in self.threats if e['arrival_delay'] is not None]),
            advance_episodes=len(self.advances),advance_time_s=sum(e['end']-e['start'] for e in self.advances),
            advance_capture_associated_episodes=sum(e['capture_within_or_10s_after'] for e in self.advances))
