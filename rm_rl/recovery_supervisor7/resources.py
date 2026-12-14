from rm_rl.waypoint.protocol27 import value


class ResourceDemand:
    """Independent HP/ammunition requirements with confirmed completion.

    A completed requirement never forces a minimum-duration trip. Missing data
    cannot create an ammunition deficit or satisfy an existing requirement.
    """
    def __init__(self,hp_enter=.4,hp_leave=.8,ammo_enter=0.,ammo_leave=100.,confirm_s=2.):
        self.hp_enter=hp_enter;self.hp_leave=hp_leave;self.ammo_enter=ammo_enter;self.ammo_leave=ammo_leave;self.confirm_s=confirm_s
        self.active=False;self.hp_required=False;self.ammo_required=False;self.since=None;self.ready_since=None
        self.hp_ready=False;self.ammo_ready=False;self.ready=False;self.completed=False;self.reason='idle';self.now=0.

    def update(self,obs,now):
        self.now=now;self.completed=False
        if value(obs,'ally.7.alive')==0:
            self.active=False;self.hp_required=self.ammo_required=False;self.ready_since=None;self.ready=False;self.reason='dead';return False
        hp,maximum,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
        fraction=None if hp is None or maximum is None or maximum<=0 else hp/maximum
        low_hp=fraction is not None and fraction<self.hp_enter
        no_ammo=ammo is not None and ammo<=self.ammo_enter
        if not self.active and (low_hp or no_ammo):
            self.active=True;self.since=now;self.hp_required=low_hp;self.ammo_required=no_ammo;self.ready_since=None
        elif self.active:
            self.hp_required|=low_hp;self.ammo_required|=no_ammo
        self.hp_ready=not self.hp_required or fraction is not None and fraction>=self.hp_leave
        self.ammo_ready=not self.ammo_required or ammo is not None and ammo>=self.ammo_leave
        self.ready=self.active and self.hp_ready and self.ammo_ready
        if self.active:
            if self.ready:
                if self.ready_since is None:self.ready_since=now
                self.reason='confirming_completion'
                if now-self.ready_since+1e-8>=self.confirm_s:
                    self.active=False;self.completed=True;self.reason='requirements_satisfied';self.ready_since=None
            else:
                self.ready_since=None;self.reason='hp_and_ammo' if self.hp_required and self.ammo_required else 'hp' if self.hp_required else 'ammo'
        elif not self.completed:self.reason='idle'
        return self.active

    @property
    def ammunition_only(self):return self.active and self.ammo_required and self.hp_ready and not self.ammo_ready

    def audit(self):
        return dict(active=self.active,hp_required=self.hp_required,ammo_required=self.ammo_required,hp_ready=self.hp_ready,
            ammo_ready=self.ammo_ready,confirming=self.ready,completed=self.completed,reason=self.reason,
            elapsed=0. if self.since is None else self.now-self.since)
