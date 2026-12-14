"""Check every exported policy and replay its stored development rollouts."""
from indoor import *

def main():
    torch.set_num_threads(1)
    frozen=read(ROOT/'freeze.json')
    dev=dataset('dev')
    for key,expected in frozen['model_hashes'].items():
        folder=ROOT/'models'/key
        assert sha(folder/'model.pt')==expected
        model=load(folder/'model.pt')
        assert np.array_equal(run(dev,8841,net=model),np.load(folder/'dev.npy'))
        print(key,'OK')
    assert len(frozen['model_hashes'])==12
if __name__=='__main__':main()
