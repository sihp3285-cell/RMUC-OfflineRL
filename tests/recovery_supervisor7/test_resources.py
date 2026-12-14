import unittest
import numpy as np
from rm_rl.waypoint.protocol27 import FIELD_INDEX,FIELDS
from rm_rl.recovery_supervisor7.resources import ResourceDemand


def observation(hp=400.,ammo=150.,alive=1.,maximum=400.):
    row=np.zeros(334,np.float32)
    for name,v in [('hp',hp),('allowance',ammo),('alive',alive),('max_hp',maximum),('x',2.),('y',12.)]:
        if v is None:continue
        i=FIELD_INDEX['ally.7.'+name];row[3*i]=v/FIELDS[i].scale;row[3*i+1]=1.
    return row


class DemandTests(unittest.TestCase):
    def test_full_hp_revival_cancels_without_six_second_trip(self):
        d=ResourceDemand();self.assertTrue(d.update(observation(hp=70,ammo=56),0.))
        self.assertTrue(d.update(observation(ammo=56),1.));self.assertTrue(d.ready)
        self.assertFalse(d.update(observation(ammo=56),3.));self.assertTrue(d.completed)

    def test_full_hp_empty_ammunition_requires_supply(self):
        d=ResourceDemand();self.assertTrue(d.update(observation(ammo=0),0.));self.assertTrue(d.ammunition_only)
        self.assertTrue(d.update(observation(ammo=99),1.));self.assertFalse(d.ready)
        self.assertTrue(d.update(observation(ammo=100),2.));self.assertTrue(d.ready)
        self.assertFalse(d.update(observation(ammo=100),4.))

    def test_missing_ammunition_neither_starts_nor_completes_need(self):
        d=ResourceDemand();self.assertFalse(d.update(observation(ammo=None),0.))
        d.update(observation(ammo=0),1.);d.update(observation(ammo=100),2.)
        self.assertTrue(d.update(observation(ammo=None),5.));self.assertFalse(d.ready)

    def test_low_hp_respawn_still_requires_real_hp_threshold(self):
        d=ResourceDemand();d.update(observation(hp=40),0.)
        self.assertTrue(d.update(observation(hp=300),6.));self.assertFalse(d.ready)
        self.assertTrue(d.update(observation(hp=320),7.));self.assertFalse(d.update(observation(hp=320),9.))

    def test_empty_ammunition_added_to_existing_hp_task(self):
        d=ResourceDemand();d.update(observation(hp=100),0.)
        self.assertTrue(d.update(observation(hp=350,ammo=0),5.));self.assertFalse(d.ready)
        self.assertTrue(d.ammo_required);self.assertTrue(d.hp_required)

    def test_dead_robot_clears_old_need(self):
        d=ResourceDemand();d.update(observation(hp=40),0.)
        self.assertFalse(d.update(observation(hp=0,ammo=0,alive=0),1.))
        self.assertFalse(d.update(observation(hp=400,ammo=56),2.))


if __name__=='__main__':unittest.main()
