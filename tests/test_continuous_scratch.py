import numpy as np
import torch
from rm_rl.continuous_scratch.model import Policy,decode,SELF_X,SELF_Y
from rm_rl.continuous_scratch.train import advantages,load_model,save


def test_coordinates_follow_received_origin_and_cover_field():
    x=np.zeros(334,np.float32);x[SELF_X]=.25;x[SELF_Y]=.75
    np.testing.assert_allclose(decode(np.zeros(2),x),[7,11.25])
    np.testing.assert_allclose(decode(np.ones(2)*20,x),[28,15])
    np.testing.assert_allclose(decode(-np.ones(2)*20,x),[0,0],atol=1e-6)
    goals=decode(np.linspace(-2,2,101)[:,None]*np.ones((1,2)),np.repeat(x[None],101,0))
    assert len(np.unique(goals,axis=0))==101


def test_actor_independent_of_privileged_information():
    torch.set_num_threads(1);torch.manual_seed(12)
    p=Policy(np.zeros((3,30,56),np.float32));x=torch.randn(3,2,334);h=torch.zeros(2,128)
    a,v,_=p(x,h,torch.zeros(3,2,53));b,_,_=p(x,h,torch.ones(3,2,53))
    torch.testing.assert_close(a.mean,b.mean)
    v.sum().backward()
    assert all(w.grad is None for w in p.encoder.parameters())
    assert all(w.grad is None for w in p.rnn.parameters())


def test_recurrent_rollout_replay_and_episode_reset():
    p=Policy(np.zeros((3,30,56),np.float32));x=torch.randn(4,2,334);h=torch.zeros(2,128)
    starts=torch.tensor([[1,1],[0,0],[1,0],[0,0]],dtype=torch.float32)
    whole,_,_=p(x,h,starts=starts);parts=[]
    for i in range(4):
        d,_,h=p(x[i:i+1],h,starts=starts[i:i+1]);parts.append(d.mean)
    torch.testing.assert_close(whole.mean,torch.cat(parts))


def test_time_limit_bootstrap_does_not_leak_reset_episode():
    # Truncation reward includes gamma * V(final observation). Done stops GAE
    # from using the following reset world's unrelated high value.
    rewards=np.array([[1+.9*4],[2]],np.float32)
    values=np.array([[3],[100]],np.float32);done=np.ones((2,1),np.float32)
    a,ret=advantages(rewards,values,done,np.array([500]),.9,.95)
    np.testing.assert_allclose(ret[:,0],[4.6,2],atol=1e-5)
    _,true_terminal=advantages(np.array([[1]],np.float32),values[:1],done[:1],np.array([500]),.9,.95)
    assert true_terminal.item()==1
