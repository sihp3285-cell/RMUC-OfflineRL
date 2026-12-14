import json
from pathlib import Path
import unittest
import numpy as np
from rm_rl.waypoint.protocol27 import FIELD_INDEX
from rm_rl.recovery_bootstrap.boundary import IntentFilter
from rm_rl.recovery_bootstrap.common import inverse_decode
from rm_rl.continuous_scratch.model import decode

ROOT=Path(__file__).resolve().parents[1]


def observation(x=5.,y=12.,hp=40.):
    obs=np.zeros(334,np.float32)
    for k,v,scale in [('x',x,28.),('y',y,15.),('hp',hp,1000.),('max_hp',400.,1000.),('alive',1.,1.)]:
        i=3*FIELD_INDEX['ally.7.'+k];obs[i]=v/scale;obs[i+1]=1.
    return obs


class PilotContracts(unittest.TestCase):
    def filter(self):
        f=IntentFilter(dict(deadband=.25,confirm_s=0.,min_hold_s=.5,cluster_radius=1.),1.)
        f.origin=np.array([5.,5.]);return f

    def test_reversal_waits_but_remote_legal_goal_remains_possible(self):
        f=self.filter();np.testing.assert_array_equal(f.update([15.,5.],0.),[15.,5.])
        np.testing.assert_array_equal(f.update([1.,5.],1.),[15.,5.]);self.assertTrue(f.suppressed)
        np.testing.assert_array_equal(f.update([1.,5.],2.),[1.,5.])

    def test_unconfirmed_alternating_reverse_is_not_immediately_adopted(self):
        f=self.filter();f.update([15.,5.],0.)
        f.update([1.,5.],1.);f.update([15.,5.],2.)
        np.testing.assert_array_equal(f.update([1.,5.],3.),[15.,5.])

    def test_geometric_escape_bypasses_reversal_confirmation(self):
        f=self.filter();f.update([15.,5.],0.);f.emergency=True
        np.testing.assert_array_equal(f.update([1.,5.],1.),[1.,5.])

    def test_reached_destination_can_move_to_next_goal_without_reverse_delay(self):
        f=self.filter();f.update([5.1,5.],0.)
        np.testing.assert_array_equal(f.update([1.,5.],1.),[1.,5.])

    def test_demonstration_labels_roundtrip_to_continuous_coordinates(self):
        obs=np.stack([observation(),observation(20.,4.),observation(14.,7.)])
        goals=np.array([[2.7,13.],[25.,3.],[14.,7.]],np.float32)
        np.testing.assert_allclose(decode(inverse_decode(goals,obs),obs),goals,atol=2e-6)

    def test_teacher_uses_received_location_and_public_map_without_world(self):
        from rm_rl.recovery_bootstrap.env import Teacher
        from rm_rl.specialist7.env import Env
        from rm_rl.continuous_recovery.env import contains
        c=json.loads((ROOT/'configs/radar/recovery_bootstrap_v1.json').read_text());env=Env(c)
        t=Teacher(env.guard.arena,env.guard);a=t.predict(observation());b=t.predict(observation(hp=300.))
        self.assertTrue(contains(a,t.zone));self.assertTrue(t.guard.valid(a));np.testing.assert_array_equal(a,b);env.close()

    def test_bc_updates_independent_actor_and_rnn_without_critic_gradient(self):
        import torch
        from rm_rl.continuous_recovery.model import load
        from rm_rl.recovery_bootstrap.training import imitation
        from rm_rl.continuous_tasks.common import digest
        c=json.loads((ROOT/'configs/radar/recovery_bootstrap_v1.json').read_text());torch.set_num_threads(1)
        before=digest(c['chase']);model,_=load(c['chase'])
        obs=np.stack([observation(5.,12.),observation(4.,12.4),observation(3.,13.)]);goal=np.array([[2.7,13.]]*3,np.float32)
        e=dict(obs=obs,goal=goal,latent=inverse_decode(goal,obs),start=np.array([1.,0.,0.],np.float32),weight=np.array([4.,2.,1.],np.float32))
        loss,_=imitation(model,[e],c);loss.backward()
        self.assertGreater(float(model.actor.weight.grad.norm()),0.)
        self.assertGreater(float(model.rnn.weight_ih_l0.grad.norm()),0.)
        self.assertTrue(all(p.grad is None for p in model.critic.parameters()));self.assertEqual(digest(c['chase']),before)

    def test_success_without_reasonable_path_cannot_pass(self):
        from rm_rl.recovery_bootstrap.training import quality
        m=dict(courses={'edge':dict(recovery_rate=1.),'near':dict(recovery_rate=1.)},deaths=0,effective_invalid=0.,mean_duration_s=10.,motion=dict(path_m=100.,stuck_decisions=0,reversals=0))
        teacher=dict(mean_duration_s=10.,motion=dict(path_m=10.,stuck_decisions=0,reversals=0))
        self.assertFalse(quality(m,teacher)['passed'])

    def test_motion_includes_first_step_and_has_json_safe_counters(self):
        from rm_rl.recovery_bootstrap.evaluate import motion
        report=motion([dict(before_position=[0.,0.],position=[1.,0.],goal=[2.,0.]),dict(before_position=[1.,0.],position=[0.,0.],goal=[-1.,0.])])
        self.assertEqual(report['path_m'],2.);self.assertEqual(report['reversals'],1)
        self.assertEqual(json.loads(json.dumps(report)),report)

    def test_bc_resume_rejects_changed_fingerprint_before_training(self):
        import tempfile
        from rm_rl.continuous_recovery.model import load,save
        from rm_rl.recovery_bootstrap.training import bc
        c=json.loads((ROOT/'configs/radar/recovery_bootstrap_v1.json').read_text());model,_=load(c['chase'])
        with tempfile.TemporaryDirectory() as directory:
            out=Path(directory);save(out/'last.pt',model,c,'different-run',epoch=1,supervised_updates=1)
            with self.assertRaisesRegex(ValueError,'cannot resume'):bc(c,[],out,'expected-run',{},lambda **kw:None)


if __name__=='__main__':unittest.main()
