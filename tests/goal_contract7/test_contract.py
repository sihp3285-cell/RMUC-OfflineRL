import unittest
import numpy as np
from rm_rl.goal_contract7.task import Task,OBS_DIM,GOAL_FIELDS
from rm_rl.waypoint.protocol27 import FIELD_INDEX,FIELDS


def observation(**fields):
    obs=np.zeros(334,np.float32)
    for name,val in fields.items():
        i=FIELD_INDEX[name];obs[3*i]=val/FIELDS[i].scale;obs[3*i+1]=1.
    return obs


class FakePlanner:
    class Guard:
        arena={'zones':[dict(id='red_supply',polygon=[[0,0],[3,0],[3,3],[0,3]],x=1.5,y=1.5)]}
    guard=Guard()
    def waypoint(self,a,b):return np.asarray(b)


class ContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import json
        from pathlib import Path
        from rm_rl.specialist7.runtime import setup
        setup(json.loads(Path('configs/radar/goal_contract7_aggressive_v1.json').read_text()))

    def test_dimension(self):
        self.assertEqual(OBS_DIM,366);self.assertEqual(len(set(GOAL_FIELDS)),32)

    def test_single_and_multiple_course_scheduling(self):
        from rm_rl.goal_contract7.parallel import course_for
        for courses in [['near'],['near','mid'],['near','mid','far']]:
            c=dict(kind='recovery',train_courses=courses)
            self.assertEqual([course_for(c,i) for i in range(12)],[courses[i%len(courses)] for i in range(12)])

    def test_reserved_budget_still_validates_final_checkpoint(self):
        from rm_rl.goal_contract7.training import validation_due
        c=dict(validate_every=8192,ppo_steps=15872)
        self.assertFalse(validation_due(c,1024,0))
        self.assertTrue(validation_due(c,8192,0))
        self.assertTrue(validation_due(c,15872,8192))
        self.assertFalse(validation_due(c,15872,15872))

    def test_deadline_not_reset_by_coordinate_updates(self):
        task=Task('recovery',FakePlanner(),0.,10.);task.goal=np.array([1.5,1.5])
        obs=observation(**{'ally.7.x':5.,'ally.7.y':5.,'ally.7.hp':40.,'ally.7.max_hp':400.})
        task.update(obs,0.)
        for t in range(1,12):task.goal=np.array([1.5,1.5]);task.update(obs,float(t))
        self.assertEqual(task.phase,'failed');self.assertEqual(task.start,0.)
        task.update(obs,12.);self.assertEqual(task.phase,'failed')

    def test_target_lock_and_expiry(self):
        from unittest.mock import patch
        planner=FakePlanner();planner.safe=type('Safe',(),{'valid':lambda self,p:True})()
        task=Task('chase',planner,0.,60.)
        obs=observation(**{'ally.7.x':5.,'ally.7.y':5.,'enemy.7.x':9.,'enemy.7.y':5.,'enemy.7.alive':1.})
        task.update(obs,0.);self.assertEqual(task.target,7)
        obs2=observation(**{'ally.7.x':5.,'ally.7.y':5.,'enemy.7.x':9.,'enemy.7.y':5.,'enemy.7.alive':1.,'enemy.3.x':6.,'enemy.3.y':5.,'enemy.3.alive':1.})
        task.update(obs2,1.);self.assertEqual(task.target,7)
        self.assertEqual(task.vector().shape,(32,))


if __name__=='__main__':unittest.main()
