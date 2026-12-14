import copy
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np

from rm_rl.specialist7.boundary import DestinationGuard, repair, Boundary
from rm_rl.specialist7.weapons import install, certify
from rm_rl.waypoint.protocol27 import FIELD_INDEX


class Guard:
    margin=.4
    boxes=[(7.8045,.05,5.0745,.475,1.,0.)]
    def valid(self,p):return DestinationGuard(self,0).valid(p)


class Contracts(unittest.TestCase):
    def test_side_repair_leaves_kerb_when_origin_is_also_invalid(self):
        g=DestinationGuard(Guard());raw=np.array([9.96,.307]);origin=np.array([9.255,.438])
        goal=repair(raw,origin,g)
        self.assertIsNotNone(goal);self.assertTrue(g.valid(goal));self.assertLess(np.linalg.norm(goal-raw),.4)
        # Even stopping .08 m short of a target remains outside physical guard.
        self.assertTrue(Guard().valid(goal+[0.,-.08]))

    def test_remote_legal_goal_is_not_limited_by_shooting_range(self):
        g=DestinationGuard(Guard());goal=repair([25.,10.],[2.,6.],g)
        np.testing.assert_allclose(goal,[25.,10.])

    def test_invalid_nonfinite_goal_does_not_poison_history(self):
        b=Boundary(dict(deadband=.25,confirm_s=0.,min_hold_s=.5,cluster_radius=1.),{})
        f=np.zeros(318,np.float32)
        for k,v,scale in [('x',5.,28),('y',7.,15)]:
            i=FIELD_INDEX['ally.7.'+k]*3;f[i]=v/scale;f[i+1]=1.
        b.apply(f,[float('nan'),0.],1.,Guard())
        self.assertTrue(np.isfinite(b.vector(f,1.)).all())

    def test_target_priority_retained_and_aircraft_filtered_for_both_teams(self):
        m=SimpleNamespace()
        m.enemy_target=lambda r,c,reach:min(c.obs['enemies'],key=lambda e:e['hp'],default=None)
        m.weapon=lambda r,c,reach=10,structures=True,drones_too=True:dict(fire=m.enemy_target(r,c,reach) is not None)
        install(m)
        for team,other in [('red','blue'),('blue','red')]:
            r=dict(id=team+'-7',slot=7,role='sentry',team=team,x=0.,y=0.)
            es=[dict(id=other+'-3',slot=3,role='infantry',team=other,x=4.,y=0.,hp=90),
                dict(id=other+'-4',slot=4,role='infantry',team=other,x=6.,y=0.,hp=10),
                dict(id=other+'-6',slot=6,role='aerial',team=other,x=2.,y=0.,hp=1),
                dict(id=other+'-7',slot=7,role='sentry',team=other,x=7.01,y=0.,hp=1)]
            ctx=SimpleNamespace(time=1.,enemy=other,obs=dict(enemies=es,bases={other:dict(x=25.,y=0.)}),
                                hostile_outpost=lambda:None,enemy_base_vulnerable=lambda:False)
            self.assertTrue(m.weapon(r,ctx)['fire'])
            self.assertEqual(m._specialist7_weapon_audit['recent'][r['id']]['selected']['slot'],4)
            certify(m,dict(time=1.,robots=[r]),{'7':dict(fire=True)},team)
            self.assertEqual(len(ctx.obs['enemies']),4)

    def test_unattributed_fire_cannot_pass_the_gate(self):
        m=SimpleNamespace(weapon=lambda r,c,**kw:dict(fire=True))
        install(m);r=dict(id='red-7',slot=7,role='sentry',team='red',x=0.,y=0.)
        c=SimpleNamespace(time=0.,enemy='blue',obs=dict(enemies=[],bases={'blue':dict(x=20.,y=0.)}),hostile_outpost=lambda:None,enemy_base_vulnerable=lambda:False)
        with self.assertRaises(RuntimeError):m.weapon(r,c)

    def test_closed_specialist_gate_preserves_chase_commands(self):
        import torch
        from rm_rl.specialist7.policy import Controller
        root=Path(__file__).resolve().parents[1]
        c=json.loads((root/'configs/radar/specialists7_v1.json').read_text());torch.set_num_threads(1)
        a=Controller(c,'chase');b=Controller(c,'candidate',recovery=c['chase'])
        obs=np.zeros(334,np.float32)
        for name,val,scale in [('x',8.,28.),('y',6.,15.),('hp',400.,1000.),('max_hp',400.,1000.),('alive',1.,1.)]:
            i=FIELD_INDEX['ally.7.'+name]*3;obs[i]=val/scale;obs[i+1]=1.
        env=SimpleNamespace(frame={'time':0.})
        for i in range(10):
            env.frame['time']=float(i);row=dict(obs=obs,decision_active=True,rnn_reset=i==0)
            np.testing.assert_array_equal(a.predict(env,row),b.predict(env,row))
        for name,p in a.models['chase'].named_parameters():
            self.assertNotEqual(p.data_ptr(),dict(b.models['recovery'].named_parameters())[name].data_ptr())

    def test_full_promotion_cannot_trade_deaths_for_a_higher_score(self):
        from rm_rl.specialist7.evaluate import promotion
        base=dict(wins=5,deaths=1.,enemy_control_fraction=.3,damage_dealt_per_alive_min=300.)
        baseline=dict(chase=base,v3=dict(base,wins=4))
        candidate=dict(wins=10,deaths=2.,enemy_control_fraction=.1,damage_dealt_per_alive_min=600.)
        self.assertFalse(promotion(candidate,baseline)['passed'])
        self.assertFalse(promotion(dict(base,wins=3),baseline)['passed'])
        self.assertTrue(promotion(dict(base),baseline)['passed'])

    def test_defense_training_mask_does_not_reset_frozen_helper_memory(self):
        from unittest.mock import patch
        from rm_rl.specialist7.defense import DefenseEnv
        from rm_rl.specialist7.env import Env
        env=DefenseEnv.__new__(DefenseEnv);env.side='red';env.last_train_mode='recovery';env.last_active=True;env.hold_s=0.
        env.features=np.zeros(318,np.float32)
        for name,val,scale in [('x',5.,28.),('y',7.,15.),('alive',1.,1.)]:
            i=3*FIELD_INDEX['ally.7.'+name];env.features[i]=val/scale;env.features[i+1]=1.
        env.command=Boundary(dict(deadband=.25,confirm_s=0.,min_hold_s=.5,cluster_radius=1.),{})
        env.frame=dict(time=10.,robots=[dict(team='red',slot=7,x=5.,y=7.,alive=True)],positions={'red_outpost':dict(controller='blue')})
        env.guard=SimpleNamespace(arena={'zones':[]});seen=[]
        env.controller=SimpleNamespace(mode='recovery',choose=lambda obs,now:'recovery',predict=lambda obj,row,defense_goal:seen.append(row['rnn_reset']) or defense_goal)
        with patch('rm_rl.continuous_tasks.env.privileged',return_value=np.zeros(32,np.float32)):
            row=env.observation()
        self.assertTrue(row['rnn_reset']);self.assertFalse(row['controller_rnn_reset'])
        with patch.object(Env,'step',return_value=dict(done=False)):
            result=env.step([10.,7.])
        self.assertEqual(seen,[False]);self.assertFalse(result['action_active'])

    def test_director_accepts_branch_timestamp_in_progress_event(self):
        import tempfile
        import contextlib
        import io
        from rm_rl.specialist7.run import record_event
        with tempfile.TemporaryDirectory() as directory,contextlib.redirect_stdout(io.StringIO()):
            root=Path(directory)
            record_event(root,status='initializing_workers',branch='recovery_a',time=123.)
            row=json.loads((root/'progress.json').read_text())
            self.assertEqual(row['time'],123.)
            self.assertEqual(json.loads((root/'events.jsonl').read_text()),row)

    def test_composition_vetoes_unrecovered_needs_and_hidden_group_collapse(self):
        from rm_rl.specialist7.quality import composition_quality,normal_recovery
        self.assertEqual(normal_recovery([dict(alive=True,weak=True,hp=40),dict(alive=True,weak=False,hp=80)]),(1,1))
        metrics=dict(recovery_events=[dict(hp=True,recovered=None)],life_weak_events=[],win=1.,enemy_control_fraction=.2,deaths=1.)
        baseline=[dict(policy='chase',job=dict(opponent='a'),metrics=dict(metrics))]
        candidate=[dict(policy='candidate',job=dict(opponent='a'),metrics=dict(metrics))]
        self.assertFalse(composition_quality(candidate,baseline)['passed'])
        candidate[0]['metrics']=dict(metrics,recovery_events=[],enemy_control_fraction=.5)
        self.assertFalse(composition_quality(candidate,baseline)['passed'])


if __name__=='__main__':unittest.main()
