import hashlib
import json
from pathlib import Path
import time
from rm_rl.specialist7.runtime import ROOT, fingerprint as parent_fingerprint
from rm_rl.continuous_tasks.common import digest,write


def fingerprint(c):
    _,hashes=parent_fingerprint(c)
    hashes.update({str(p):digest(p) for p in (ROOT/'rm_rl/recovery_bootstrap').glob('*.py')})
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    return signature,hashes


def verify(c):
    m=json.loads((Path(c['output'])/'manifest.json').read_text())
    changed=[p for p,h in m['hashes'].items() if digest(p)!=h]
    if changed:raise RuntimeError('Frozen pilot dependency changed: '+repr(changed))
    if digest(c['chase'])!=c['chase_sha256']:raise RuntimeError('Frozen chase changed')


def event(root,**fields):
    row={'time':time.time()};row.update(fields);root=Path(root)
    write(root/'progress.json',row)
    with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)


def inverse_decode(goal,obs):
    import numpy as np
    from rm_rl.continuous_scratch.model import SELF_X,SELF_Y
    origin=np.clip(np.stack([obs[...,SELF_X],obs[...,SELF_Y]],-1),0,1)*[28.,15.]
    delta=np.asarray(goal)-origin
    span=np.where(delta>=0,np.array([28.,15.])-origin,origin)
    return np.arctanh(np.clip(delta/np.maximum(span,1e-6),-.999,.999)).astype(np.float32)
