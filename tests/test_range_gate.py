import unittest
from types import SimpleNamespace
from scripts.arena.range_gate import install


def fixture():
    module = SimpleNamespace(ballistic_reachable=lambda r,t:True,intercept=lambda r,t:dict(t,x=t['x']+2))
    module.enemy_target=lambda r,c,reach:None
    module.drone_target=lambda r,c,reach=5:None
    module.structure_target=lambda r,c:c.hostile_outpost()
    def weapon(r,c,reach=10,structures=True,drones_too=True):
        target=module.enemy_target(r,c,reach)
        if target is None and drones_too:target=module.drone_target(r,c)
        if target is None and structures:target=module.structure_target(r,c)
        return {'fire':True,'aim':0.} if target is not None else {}
    module.weapon=weapon
    robot=dict(team='red',x=0.,y=0.)
    ctx=SimpleNamespace(obs={'enemies':[],'bases':{'blue':dict(x=6.,y=0.)}},enemy='blue',
        hostile_outpost=lambda:dict(x=11.,y=0.,kind='outpost'),enemy_base_vulnerable=lambda:True)
    return module,robot,ctx


class RangeTests(unittest.TestCase):
    def test_robot_boundary_uses_current_target_not_predicted_intercept(self):
        m,r,c=fixture();install(m,'red','capped7')
        c.obs['enemies']=[dict(x=7.,y=0.,alive=True,hp=100)]
        self.assertTrue(m.weapon(r,c,structures=False)['fire'])
        c.obs['enemies'][0]['x']=7.01
        self.assertEqual(m.weapon(r,c,structures=False),{})
    def test_far_outpost_does_not_hide_eligible_near_base(self):
        m,r,c=fixture();counts=install(m,'red','capped7')
        self.assertTrue(m.weapon(r,c)['fire']);self.assertEqual(counts['fire_requests.base'],1)
        c.obs['bases']['blue']['x']=7.01;self.assertEqual(m.weapon(r,c),{})
    def test_legacy_structure_logic_preserved(self):
        m,r,c=fixture();counts=install(m,'red','legacy10')
        self.assertTrue(m.weapon(r,c)['fire']);self.assertEqual(counts['fire_max_m'],11.)
    def test_opponent_is_not_capped(self):
        m,r,c=fixture();counts=install(m,'red','capped7');r['team']='blue'
        self.assertTrue(m.weapon(r,c)['fire']);self.assertEqual(counts['control_cycles'],0)
    def test_both_teams_ground_only_and_historical_default(self):
        m,r,c=fixture();m.drone_target=lambda r,c,reach=5:dict(x=2.,y=0.)
        audit=install(m,None,'capped7',allow_drones=False)
        self.assertIsNone(m.drone_target(r,c))
        self.assertEqual(m.weapon(r,c,structures=False),{})
        r['team']='blue';self.assertEqual(m.weapon(r,c,structures=False),{})
        self.assertEqual(audit['fire_requests.drone'],0)
        m,r,c=fixture();m.drone_target=lambda r,c,reach=5:dict(x=2.,y=0.)
        install(m,'red','capped7')
        self.assertTrue(m.weapon(r,c,structures=False)['fire'])
    def test_aircraft_cannot_enter_through_enemy_robot_list(self):
        m,r,c=fixture();install(m,None,'capped7',allow_drones=False)
        c.obs['enemies']=[dict(x=2.,y=0.,alive=True,hp=100,slot=6,role='aerial')]
        self.assertEqual(m.weapon(r,c,structures=False),{})


if __name__=='__main__':unittest.main()
