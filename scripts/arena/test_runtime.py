"""Run with python -S: only the standard library and the public Arena SDK."""
import copy
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'arena_ref/arena-1.0.0/app/rmuc_arena'))
spec = importlib.util.spec_from_file_location('arena_strategy', ROOT / 'arena_ref/strategy.py')
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
ARENA = json.loads((ROOT / 'arena_ref/arena-1.0.0/app/config/rules.json').read_text())['maps']['rmuc2027']


def fixture():
    robot = dict(id='red-7', slot=7, model_slot=7, role='sentry', team='red', x=10.8, y=7.5,
                 z=.3, hp=400., max_hp=400., heat=0., max_heat=260., alive=True,
                 aim=0., heading=0., pitch=0., ammo=300, vx=0., vy=0., weak=False,
                 level=1, posture='move', posture_ready_at=0, power_limit=100.)
    enemies = [dict(robot, id='blue-'+str(i), slot=i, team='blue', role='infantry',
                    x=14.+i/10, y=7., aim=math.pi) for i in (3, 4)]
    return dict(season='2027', team='red', time=10., tick=200, controlled_ids=['7'],
                robots=[robot], enemies=enemies, enemy_drones=[], arena=ARENA,
                teams={'red': {'resources': 800}}, positions={}, referee={'robots': enemies},
                bases={t:dict(x=x,y=7.5,z=0,hp=10000,max_hp=10000) for t,x in [('red',2.4),('blue',25.6)]},
                outposts={t:dict(x=x,y=11.4,z=0,hp=1500,max_hp=1500) for t,x in [('red',11.),('blue',17.)]})


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        s.RL_MODE = 'model'
        self.obs = fixture()
        self.robot = self.obs['robots'][0]

    def test_export_and_probability_contract(self):
        self.assertLess((ROOT/'arena_ref/strategy.py').stat().st_size, 512*1024)
        p=s.rl_target_probs(s.rl_observation(self.robot,self.obs,{}))
        self.assertEqual(len(p),7)
        self.assertEqual(p[4],0)
        self.assertAlmostEqual(sum(p),1.)
        self.assertTrue(all(math.isfinite(v) for v in p))

    def test_mirror(self):
        a=s.rl_observation(self.robot,self.obs,{})
        obs=copy.deepcopy(self.obs);obs['team']='blue'
        for r in obs['robots']+obs['enemies']:
            r['x'],r['y']=28-r['x'],15-r['y'];r['aim']+=math.pi
            r['team']='blue' if r['team']=='red' else 'red'
        obs['teams']={'blue':{'resources':800}}
        b=s.rl_observation(obs['robots'][0],obs,{})
        for x,y in zip(a,b):self.assertAlmostEqual(x,y,places=6)

    def test_no_position_leak_and_missing_slots(self):
        self.obs['enemies']=[]
        a=s.rl_observation(self.robot,self.obs,{})
        for j in (2,3):
            k=71+j*12
            self.assertEqual(a[k:k+3],[0.,0.,1.])
            self.assertEqual(a[k+6],0.)
            self.assertEqual(a[k+4],1.) # public health, but no position
        self.assertEqual(a[26:35],[0.]*9) # absent engineer, fixed slot

    def test_selected_target_visibility_and_no_target(self):
        ctx=s.Context(self.obs,{'rl_target':{'next_inference':11.,'probs':[0,0,.2,.7,0,0,.1]}})
        with patch.object(s,'ballistic_reachable',return_value=True),patch.object(s,'intercept',side_effect=lambda r,t:t):
            self.assertEqual(s.enemy_target(self.robot,ctx,10)['slot'],4)
            self.obs['enemies'][1]['invulnerable']=True
            self.assertEqual(s.enemy_target(self.robot,ctx,10)['slot'],3)
            self.obs['enemies']=[]
            self.assertIsNone(s.enemy_target(self.robot,ctx,10))
            self.obs['enemies']=fixture()['enemies']
            ctx.state['rl_target']['probs']=[0,0,.1,.1,0,0,.8]
            self.assertIsNone(s.enemy_target(self.robot,ctx,10))

    def test_cache_and_failure_counter(self):
        ctx=s.Context(self.obs,{})
        with patch.object(s,'rl_target_probs',wraps=s.rl_target_probs) as fn:
            s.enemy_target(self.robot,ctx,10)
            ctx.time+=.1;s.enemy_target(self.robot,ctx,10)
            self.assertEqual(fn.call_count,1)
            ctx.time+=1.;s.enemy_target(self.robot,ctx,10)
            self.assertEqual(fn.call_count,2)
        ctx.time+=2.
        with patch.object(s,'rl_target_probs',side_effect=ValueError('test failure')):
            s.enemy_target(self.robot,ctx,10)
        self.assertEqual(ctx.state['rl_target']['errors'],1)
        self.assertEqual(ctx.state['rl_target']['last_error'],'test failure')

    def test_full_act_and_baseline_parity(self):
        state=None;timings=[]
        for i in range(30):
            self.obs['time']=10.+i*.1
            self.robot['ammo']=300-i
            # Direct call prevents the template's broad exception handler hiding failures.
            s.decide(self.robot,s.Context(self.obs,state or {}))
            start=time.perf_counter();actions,state=s.act(self.obs,state);timings.append(time.perf_counter()-start)
            self.assertEqual(set(actions),{'7'})
            self.assertIn('aim',actions['7'])
            json.dumps((actions,state),allow_nan=False)
            self.assertLess(len(json.dumps(state).encode()),32*1024)
            self.assertLess(len(json.dumps(actions['7']).encode()),1024)
        self.assertEqual(state['rl_target'].get('errors',0),0)
        self.assertEqual(state['rl_target']['shots'],29.)
        self.assertGreaterEqual(state['rl_target']['inferences'],2)
        s.RL_MODE='baseline'
        actual,_=s.act(self.obs,None)
        expected,_=s._rl_base_act(self.obs,None)
        self.assertEqual(actual,expected)
        print('full_act_max_ms',round(max(timings)*1000,3))
        self.assertLess(max(timings),.2)

    def test_dead_and_no_ammo(self):
        self.robot['alive']=False;self.robot['hp']=0
        actions,_=s.act(self.obs,None)
        self.assertFalse(actions['7']['fire'])
        self.robot.update(alive=True,hp=400,ammo=0)
        actions,_=s.act(self.obs,None)
        self.assertFalse(actions['7']['fire'])

    def test_moving_cold_sdk_and_low_health(self):
        durations=[]
        for pos,hp in [((2.,12.),400),((8.,3.),80),((20.,10.),400)]:
            self.robot.update(x=pos[0],y=pos[1],hp=hp)
            ctx=s.Context(self.obs,{})
            start=time.perf_counter()
            fields=s.decide(self.robot,ctx) # no broad exception suppression
            durations.append(time.perf_counter()-start)
            self.assertIn('move',fields)
            self.assertEqual(ctx.state.get('rl_target',{}).get('errors',0),0)
            json.dumps(fields,allow_nan=False)
        print('moving_cold_decide_max_ms',round(max(durations)*1000,3))
        self.assertLess(max(durations),.2)


if __name__=='__main__':unittest.main()
