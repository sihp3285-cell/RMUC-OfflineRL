import unittest
import numpy as np
from rm_rl.waypoint.protocol27 import FIELD_INDEX,FIELDS
from rm_rl.adaptive_cross7.support import ConditionalDemand,enemies


def observation(**fields):
    obs=np.zeros(334,np.float32)
    fields={'ally.7.alive':1,'ally.7.hp':400,'ally.7.max_hp':400,**fields}
    for name,v in fields.items():
        if v is None:continue
        i=FIELD_INDEX[name];obs[3*i:3*i+3]=(v/FIELDS[i].scale,1,0)
    return obs


class SupportTest(unittest.TestCase):
    def test_replenishment_window_is_bounded(self):
        d=ConditionalDemand({});o=observation(**{'ally.7.allowance':0})
        self.assertFalse(d.update(o,10));self.assertTrue(d.waiting)
        self.assertFalse(d.update(o,17));self.assertTrue(d.update(o,18));self.assertTrue(d.ammo_required)

    def test_received_replenishment_cancels_trip(self):
        d=ConditionalDemand({});self.assertFalse(d.update(observation(**{'ally.7.allowance':0}),0))
        self.assertFalse(d.update(observation(**{'ally.7.allowance':150}),3));self.assertIsNone(d.zero_since)

    def test_injury_overrides_wait(self):
        d=ConditionalDemand({});d.update(observation(**{'ally.7.allowance':100}),0)
        self.assertTrue(d.update(observation(**{'ally.7.hp':350,'ally.7.allowance':0}),1));self.assertFalse(d.waiting)

    def test_unknown_ammo_cannot_create_or_satisfy_requirement(self):
        d=ConditionalDemand({});self.assertFalse(d.update(observation(),0))
        self.assertTrue(d.update(observation(**{'ally.7.hp':200,'ally.7.allowance':0}),1))
        self.assertTrue(d.update(observation(),10));self.assertFalse(d.ammo_ready)

    def test_death_clears_resource_task(self):
        d=ConditionalDemand({});d.update(observation(**{'ally.7.hp':80}),0)
        self.assertFalse(d.update(observation(**{'ally.7.alive':0}),1));self.assertFalse(d.hp_required)

    def test_stale_and_dead_target_are_excluded(self):
        o=observation(**{'enemy.7.x':20,'enemy.7.y':5,'enemy.7.alive':1})
        self.assertEqual(len(enemies(o)),1)
        o[3*FIELD_INDEX['enemy.7.x']+2]=.8;self.assertEqual(enemies(o),[])


if __name__=='__main__':unittest.main()
