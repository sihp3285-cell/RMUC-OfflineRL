"""Critical command/observation boundaries, with simple test-only geometry."""
import numpy as np
from rm_rl.continuous_scratch.boundary import Boundary,project
from rm_rl.waypoint.protocol27 import FIELD_INDEX

class Guard:
    margin=.4
    def valid(self,p):
        x,y=p
        return np.isfinite(p).all() and .4<=x<=27.6 and .4<=y<=14.6 and not(9.<=x<=11. and 5.<=y<=10.)

def received(x=5.,y=7.,valid=True):
    f=np.zeros(318,np.float32)
    for name,val,scale in [('x',x,28),('y',y,15)]:
        i=3*FIELD_INDEX['ally.7.'+name];f[i]=val/scale;f[i+1]=valid
    return f

def boundary():return Boundary(dict(deadband=.25,confirm_s=0.,min_hold_s=.5,cluster_radius=1.),dict(max_projection_m=1.5))

def test_missing_localization_is_not_an_invalid_coordinate_decision():
    b=boundary();p=b.apply(received(valid=False),[0.,0.],0.,Guard())
    assert p is None and not b.rejected and not b.last['active'] and not b.last['raw_invalid']

def test_valid_remote_endpoint_keeps_navigator_route_freedom():
    b=boundary();p=b.apply(received(),[15.,7.],1.,Guard())
    # The straight line crosses a wall, but the legal destination must remain
    # available to the existing route planner rather than be stopped at the wall.
    np.testing.assert_allclose(p,[15.,7.]);assert not b.last['projected']

def test_obstacle_endpoint_is_repaired_continuously_and_counted():
    b=boundary();p=b.apply(received(),[10.,7.13],1.,Guard())
    assert Guard().valid(p) and b.last['raw_invalid'] and b.last['projected'] and not b.rejected
    assert b.last['reason']=='obstacle' and 1.<=b.last['correction_m']<=1.5
    np.testing.assert_allclose(p[1],7.13,atol=.15)

def test_large_or_nonfinite_requests_hold_last_safe_goal_without_poisoning_input():
    b=boundary();previous=b.apply(received(),[6.,7.],1.,Guard())
    for request in [[-100.,7.],[float('nan'),1.]]:
        p=b.apply(received(),request,2.,Guard());np.testing.assert_allclose(p,previous)
        assert b.rejected and b.last['unresolved']
        assert np.isfinite(b.vector(received(),2.)).all()

def test_field_margin_repair_and_budget():
    g=Guard();a=project([28.,3.],np.array([25.,3.]),g)
    assert g.valid(a) and np.linalg.norm(a-[28.,3.])<=1.5
    assert project([-5.,3.],np.array([25.,3.]),g) is None

def test_curriculum_distinguishes_raw_repairs_from_execution_failures():
    from rm_rl.continuous_scratch.validate import curriculum_pass
    m=dict(success=.75,distance_reduction=2.,invalid_fraction=.02,effective_invalid_fraction=0.,raw_invalid_fraction=.4)
    assert curriculum_pass('approach',m,0,True)
    assert not curriculum_pass('approach',{**m,'invalid_fraction':.15},0,True)
    assert not curriculum_pass('approach',{**m,'effective_invalid_fraction':.01},0,True)
    assert not curriculum_pass('approach',{**m,'success':.25},0,True)

def test_local_search_needs_no_enemy_position_and_never_fires_blindly():
    from rm_rl.continuous_scratch.local_search import search_when_unobserved
    shot,searching=search_when_unobserved({'aim':0.},[],{},1.5)
    assert searching and abs(shot['aim']-.15)<1e-8 and shot['fire'] is False

def test_local_search_does_not_override_visible_target_tracking():
    from rm_rl.continuous_scratch.local_search import search_when_unobserved
    original=dict(aim=2.,pitch=.1,fire=True)
    shot,searching=search_when_unobserved({'aim':0.},[dict(alive=True,targetable=True)],original,1.5)
    assert not searching and shot==original

def test_map_constraint_moves_invalid_mean_toward_free_space_only():
    import torch
    from rm_rl.continuous_scratch.boundary import legality_cost
    g=Guard();g.boxes=[(10.,7.5,1.,2.5,1.,0.)]
    goals=torch.tensor([[10.2,7.],[15.,7.]],requires_grad=True)
    cost=legality_cost(goals,g);cost.sum().backward()
    assert cost[0]>0 and cost[1]==0
    assert goals.grad[0,0]<0 and goals.grad[0,1]==0
    assert torch.equal(goals.grad[1],torch.zeros(2))

def test_tensor_coordinates_match_deployed_decode():
    import torch
    from rm_rl.continuous_scratch.model import decode_tensor
    from rm_rl.continuous_scratch.model import SELF_X,SELF_Y,decode
    rng=np.random.default_rng(5);obs=np.zeros((20,334),np.float32)
    obs[:,SELF_X]=rng.uniform(.1,.9,20);obs[:,SELF_Y]=rng.uniform(.1,.9,20)
    latent=rng.normal(size=(20,2)).astype(np.float32)
    np.testing.assert_allclose(decode(latent,obs),decode_tensor(torch.from_numpy(latent),torch.from_numpy(obs)).numpy(),atol=3e-6)
