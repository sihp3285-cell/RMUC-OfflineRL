import unittest
import numpy as np
import torch
from rm_rl.continuous.control import ContinuousFilter,CommandState,MapGuard,apply_goal,OBS_DIM
from rm_rl.continuous.model import Policy,advantages,coordinates
from rm_rl.waypoint.protocol27 import FIELD_INDEX


class ContinuousTests(unittest.TestCase):
    def test_nearby_continuous_proposals_confirm(self):
        f=ContinuousFilter(confirm_s=.5,min_hold_s=1.,cluster_radius=.5)
        f.update([2,3],0)
        f.update([8,8],.5)
        np.testing.assert_allclose(f.update([8.1,8.1],1),[8.1,8.1])
        np.testing.assert_allclose(f.update([8.15,8.15],1.5),[8.1,8.1])

    def test_invalid_points_are_not_snapped(self):
        arena={'obstacles':[dict(x=4,y=4,w=2,h=2)],'forbidden':[],'outposts':{}}
        guard=MapGuard(arena)
        self.assertFalse(guard.valid([5,5]));self.assertTrue(guard.valid([8.123,9.456]))
        f=np.zeros(318,np.float32)
        for k in ('x','y'):f[3*FIELD_INDEX['ally.7.'+k]+1]=1
        state=CommandState({})
        p=apply_goal(state,f,[8.123,9.456],0,guard)
        np.testing.assert_allclose(p,[8.123,9.456],rtol=1e-6)
        np.testing.assert_allclose(apply_goal(state,f,[5,5],1,guard),p)
        f[3*FIELD_INDEX['ally.7.x']+1]=0
        self.assertIsNone(apply_goal(state,f,[9,10],2,guard))

    def test_observation_has_no_task_bits(self):
        state=CommandState({});f=np.zeros(323,np.float32)
        a=state.vector(f,0)
        other=CommandState({});f[318:]=99
        np.testing.assert_array_equal(a,other.vector(f,0));self.assertEqual(a.shape,(OBS_DIM,))

    def test_privileged_state_cannot_change_actions(self):
        torch.manual_seed(2)
        m=Policy(np.zeros((3,30,56),np.float32),53)
        x=torch.randn(3,2,OBS_DIM);h=torch.zeros(2,m.hidden)
        a,_,_=m(x,h,torch.zeros(3,2,53))
        b,_,_=m(x,h,torch.ones(3,2,53)*100)
        torch.testing.assert_close(a.means,b.means)
        torch.testing.assert_close(a.logits,b.logits)
        _,v,_=m(x,h,torch.zeros(3,2,53));v.sum().backward()
        self.assertIsNone(m.encoder[0].weight.grad)
        self.assertIsNone(m.rnn.weight_ih_l0.grad)

    def test_memory_reset_matches_new_episode(self):
        torch.manual_seed(5);m=Policy(np.zeros((3,30,56),np.float32),53)
        x=torch.randn(4,1,OBS_DIM);h=torch.randn(1,m.hidden)
        a,_,_=m(x,h,starts=torch.tensor([[0.],[0.],[1.],[0.]]))
        b,_,_=m(x[2:],torch.zeros_like(h))
        torch.testing.assert_close(a.means[2:],b.means)

    def test_terminal_return_does_not_leak_across_reset(self):
        r=np.array([[1.],[2.],[100.]],np.float32);v=np.zeros_like(r)
        a,_=advantages(r,v,np.array([[0.],[1.],[1.]],np.float32),np.zeros(1),1.,1.)
        np.testing.assert_array_equal(a[:,0],[3,2,100])

    def test_recurrent_log_prob_reproduces_rollout(self):
        torch.manual_seed(4);m=Policy(np.zeros((3,30,56),np.float32),53)
        x=torch.randn(4,2,OBS_DIM);h=torch.zeros(2,m.hidden)
        saved=[];latents=[];starts=torch.tensor([[1.,1.],[0.,0.],[0.,1.],[0.,0.]])
        for t in range(4):
            d,_,h=m(x[t:t+1],h,starts=starts[t:t+1])
            z=d.sample();latents.append(z);saved.append(d.log_prob(z))
        d,_,_=m(x,torch.zeros(2,m.hidden),starts=starts)
        torch.testing.assert_close(d.log_prob(torch.cat(latents)),torch.cat(saved))

    def test_policy_can_emit_novel_coordinate(self):
        p=coordinates(np.array([.1234,-.5678],np.float32))
        self.assertTrue(0<p[0]<28 and 0<p[1]<15)
        self.assertGreater(abs(p[0]*2-round(p[0]*2)),.01)


if __name__=='__main__':unittest.main()
