import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.goal_contract7.task import Task
from rm_rl.recovery_supervisor7.resources import ResourceDemand
from rm_rl.recovery_supervisor7.tasks import SupplyTask,ReturnTask
from rm_rl.recovery_supervisor7.boundary import Boundary,Original
from rm_rl.waypoint.protocol27 import FIELD_INDEX,FIELDS


def observation(x,y,hp=400.,ammo=150.):
    obs=np.zeros(334,np.float32)
    for key,v in dict(x=x,y=y,hp=hp,max_hp=400.,allowance=ammo,alive=1.).items():
        i=FIELD_INDEX['ally.7.'+key];obs[3*i]=v/FIELDS[i].scale;obs[3*i+1]=1
    return obs


class SupervisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from rm_rl.specialist7.runtime import setup
        cls.c=json.loads(Path('configs/radar/near_recovery_full_pilot_v1.json').read_text());setup(cls.c)
        from rmuc_arena.engine import arena_map
        from rm_rl.continuous_scratch.geometry import Geometry
        cls.planner=Planner(Geometry(arena_map('rmuc2027')))

    def test_supply_waits_for_ammunition_despite_full_hp(self):
        zone=next(z for z in self.planner.guard.arena['zones'] if z['id']=='red_supply')
        x,y=np.asarray(zone['polygon']).mean(0);d=ResourceDemand();obs=observation(x,y,ammo=0)
        d.update(obs,0);t=SupplyTask(self.planner,0,d)
        for now in range(5):d.update(obs,now);t.update(obs,now)
        self.assertEqual(t.phase,'hold');self.assertTrue(d.active);self.assertFalse(d.ready)

    def test_confirming_completion_holds_current_coordinate(self):
        d=ResourceDemand();d.update(observation(4.2,10.2,hp=70),0);t=SupplyTask(self.planner,0,d)
        obs=observation(4.2,10.2);d.update(obs,1);t.update(obs,1)
        self.assertTrue(d.ready);self.assertEqual(t.phase,'hold')
        np.testing.assert_allclose(t.goal,[4.2,10.2],atol=1e-6)

    def test_return_reaches_public_own_zone_and_has_absolute_deadline(self):
        obs=observation(2.7,12);t=ReturnTask(self.planner,0,obs)
        self.assertIsNotNone(t.fixed);self.assertTrue(self.planner.safe.valid(t.fixed))
        t.update(obs,0);t.update(obs,41)
        self.assertEqual(t.phase,'failed');self.assertEqual(t.failure,'absolute_timeout')

    def test_return_requires_arrival_and_brief_hold(self):
        t=ReturnTask(self.planner,0,observation(2.7,12));obs=observation(*t.fixed)
        t.update(obs,1);self.assertEqual(t.phase,'hold')
        t.update(obs,3);self.assertEqual(t.phase,'hold')
        t.update(obs,4);self.assertEqual(t.phase,'complete')

    def test_local_replan_is_delayed_legal_and_bounded(self):
        obs=observation(12.01674,1.22070);t=Task('chase',self.planner,0,1e9,());t.update(obs,0)
        boundary=Boundary(self.c,t,True)
        def reject(obj,*args):obj.last={'route_unavailable':True};return None
        with patch.object(Original,'apply',reject):
            self.assertIsNone(boundary.apply(obs,[12.67,.86],0,self.planner.guard))
            goal=boundary.apply(obs,[12.67,.86],3,self.planner.guard)
            self.assertIsNotNone(goal);self.assertTrue(self.planner.safe.valid(goal))
            self.assertIsNotNone(self.planner.route([12.01674,1.22070],goal))
            boundary.apply(obs,[12.67,.86],16,self.planner.guard)
            self.assertTrue(boundary.last['local_replan_exhausted']);self.assertLessEqual(boundary.attempts,2)


if __name__=='__main__':unittest.main()
