import json
from pathlib import Path
import unittest
import numpy as np
import torch
from rm_rl.continuous_tasks.common import setup
from rm_rl.continuous_scratch.train import load_model
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.continuous_recovery.control import RecoveryLatch
from rm_rl.continuous_recovery.model import migrate,SELF_X,SELF_Y
from rm_rl.continuous_recovery.env import contains

ROOT=Path(__file__).resolve().parents[1]


def features(hp=100.,valid=True):
    x=np.zeros(334,np.float32)
    for key,value in [('hp',hp),('max_hp',400.),('alive',1.)]:
        i=protocol.FIELD_INDEX['ally.7.'+key];x[3*i]=value/protocol.FIELDS[i].scale;x[3*i+1]=valid
    return x


class RecoveryContracts(unittest.TestCase):
    def test_latch_holds_through_missing_packets_and_confirms_exit(self):
        latch=RecoveryLatch()
        self.assertTrue(latch.update(features(100),0.))
        self.assertTrue(latch.update(features(400,False),8.))
        self.assertTrue(latch.update(features(340),9.))
        self.assertFalse(latch.update(features(340),11.))
        self.assertFalse(latch.update(features(200),12.))

    def test_static_semantics_preserve_original_actions_and_polygon_membership(self):
        c=json.loads((ROOT/'configs/radar/continuous_recovery7_v1.json').read_text());setup(c)
        from rmuc_arena.engine import arena_map
        torch.set_num_threads(1);torch.manual_seed(4)
        arena=arena_map('rmuc2027');old,_=load_model(c['source']);new=migrate(c['source'],arena)
        obs=torch.randn(5,3,334);obs[...,SELF_X:SELF_X+2]=torch.tensor([.2,1.]);obs[...,SELF_Y:SELF_Y+2]=torch.tensor([.8,1.])
        starts=torch.zeros(5,3);starts[2,1]=1
        with torch.no_grad():
            a,_,ah=old(obs,torch.zeros(3,128),starts=starts)
            b,_,bh=new(obs,torch.zeros(3,128),starts=starts)
        self.assertTrue(torch.equal(a.mean,b.mean));self.assertTrue(torch.equal(ah,bh))
        rng=np.random.default_rng(5);points=rng.uniform([.4,.4],[27.6,14.6],(20,2))
        x=torch.zeros(20,1,334);x[:,0,SELF_X]=torch.tensor(points[:,0]/28);x[:,0,SELF_Y]=torch.tensor(points[:,1]/15)
        x[...,SELF_X+1]=1;x[...,SELF_Y+1]=1
        semantics=new.semantic_features(x).numpy()[:,0]
        zones=[next(z for z in arena['zones'] if z['id']==side+'_'+kind) for side in ('red','blue') for kind in ('supply','central','outpost')]
        for i,p in enumerate(points):
            for j,z in enumerate(zones):self.assertEqual(bool(semantics[i,j*4+3]),contains(p,z))

    def test_return_handoff_requires_received_task_polygon_arrival(self):
        latch=RecoveryLatch(return_polygons=[[[10.,7.],[11.,7.],[11.,8.],[10.,8.]]])
        self.assertTrue(latch.update(features(100),0.))
        high=features(350)
        for key,value in [('x',2.),('y',13.)]:
            i=protocol.FIELD_INDEX['ally.7.'+key];high[3*i]=value/protocol.FIELDS[i].scale;high[3*i+1]=1
        self.assertTrue(latch.update(high,8.));self.assertTrue(latch.update(high,10.));self.assertTrue(latch.returning)
        high[SELF_X]=10.5/28.;high[SELF_Y]=7.5/15.
        self.assertTrue(latch.update(high,11.));self.assertFalse(latch.update(high,13.))

    def test_first_round_budget_and_seed_partitions(self):
        c=json.loads((ROOT/'configs/radar/continuous_recovery7_v1.json').read_text())
        self.assertEqual(sum(b['steps'] for b in c['branches']),65536)
        self.assertEqual(c['weapon_reach_m'],7.)
        training={c['train_seed_start']+b['offset']+i for b in c['branches'] for i in range(10000)}
        dev={c['dev_seed_start']+k*10000+101*i for k in range(4) for i in range(6)}
        test={c['test_seed_start']+k*10000+101*i for k in range(4) for i in range(6)}
        self.assertFalse(training&dev);self.assertFalse(training&test);self.assertFalse(dev&test)


if __name__=='__main__':unittest.main()
