"""Contracts specific to integrated tasks, not mirror tests of neural layers."""
import copy
import json
import unittest
from pathlib import Path
import numpy as np
from rm_rl.continuous_tasks.evaluate import jobs, selection
from rm_rl.continuous_tasks.report import paired
from rm_rl.continuous_tasks.scenarios import draw_family
from rm_rl.continuous_tasks.objectives import reward, readiness
from rm_rl.continuous_tasks.common import setup

ROOT=Path(__file__).resolve().parents[1]


class Contracts(unittest.TestCase):
    def setUp(self):
        self.c=json.loads((ROOT/'configs/radar/continuous_integrated_v1.json').read_text())

    def test_exact_frozen_test_allocation_and_disjoint_seeds(self):
        short,full=jobs(self.c,'test_short'),jobs(self.c,'test_full')
        self.assertEqual(len(short)*3,192);self.assertEqual(len(full)*3,144)
        dev={j['seed'] for kind in ('dev_short','dev_full') for j in jobs(self.c,kind)}
        self.assertFalse(dev & {j['seed'] for j in short+full})
        self.assertEqual(sum(j['teammate']==self.c['baseline'] for j in full),40)
        self.assertTrue(all(j['horizon']==420 for j in full))

    def test_red_blue_are_one_pair_cluster(self):
        rows=[]
        for side in ('red','blue'):
            for policy,damage in [('new',200),('original',100)]:
                rows.append(dict(job=dict(family='full',side=side,seed=1,opponent='x',teammate='y'),policy=policy,metrics={'damage_dealt':damage}))
        r=paired(rows)['metrics']['damage_dealt']
        self.assertEqual(r['n'],2);self.assertEqual(r['clusters'],1);self.assertEqual(r['difference'],100)

    def test_curriculum_preserves_all_families_and_full_games_dominate_last_phase(self):
        rng=np.random.default_rng(11);counts={}
        for _ in range(20000):
            family,horizon=draw_family(rng,'full');counts[family]=counts.get(family,0)+horizon
        self.assertEqual(set(counts),{'full','defense','supply','multi','chase'})
        self.assertGreater(counts['full']/sum(counts.values()),.77)
        self.assertLess(counts['full']/sum(counts.values()),.83)

    def test_damage_cannot_override_execution_gate(self):
        b={'all':dict(effective_invalid=0,unresolved=.1,damage_dealt_per_alive_min=100,deaths=1,duration_s=100,
             enemy_control_fraction=.5,recovery_success_rate=.5)}
        a=copy.deepcopy(b);a['all']['damage_dealt_per_alive_min']=10000;a['all']['effective_invalid']=.01
        self.assertFalse(selection(a,b,self.c)['eligible'])

    def test_potential_does_not_reward_a_repeated_supply_cycle(self):
        # Directly exercise the real objective on native frames. No hidden
        # actor input is manufactured by the reward computation.
        setup(self.c)
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        m=Match(seed=8,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(self.c['lineup'],'2027'))
        try:
            a=m.snapshot();b=copy.deepcopy(a)
            ar=next(r for r in a['robots'] if r['team']=='red' and int(r['slot'])==7)
            br=next(r for r in b['robots'] if r['team']=='red' and int(r['slot'])==7)
            ar['hp']=100;br['hp']=300
            gain=reward(a,b,'red',m.arena,1.,None,1.,False)['readiness']
            loss=reward(b,a,'red',m.arena,1.,None,1.,False)['readiness']
            self.assertAlmostEqual(gain+loss,0.)
            self.assertGreater(gain,0.)
            br['alive']=False;self.assertEqual(readiness(br),0.)
        finally:m.close()


if __name__=='__main__':unittest.main()
