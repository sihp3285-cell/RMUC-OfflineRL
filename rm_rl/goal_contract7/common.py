import hashlib
import json
from pathlib import Path
import time
from rm_rl.recovery_bootstrap.common import inverse_decode
from rm_rl.continuous_tasks.common import digest,write,ROOT


def fingerprint(c):
    previous=json.loads((ROOT/'rm_runs/radar27_recovery_bootstrap_v1/manifest.json').read_text())
    hashes=dict(previous['hashes'])
    hashes.update({str(p.resolve()):digest(p) for p in (ROOT/'rm_rl/goal_contract7').glob('*.py')})
    hashes.update({str(p.resolve()):digest(p) for p in (ROOT/'tests/goal_contract7').glob('*.py')})
    if c.get('config_file'):hashes[c['config_file']]=digest(c['config_file'])
    hashes[str(Path(c['current_recovery']).resolve())]=digest(c['current_recovery'])
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    return signature,hashes


def verify(c):
    path=Path(c.get('campaign_root',c['output']))/'manifest.json'
    manifest=json.loads(path.read_text());changed=[p for p,h in manifest['hashes'].items() if digest(p)!=h]
    if changed:raise RuntimeError('Frozen dependency changed: '+repr(changed))


def event(root,**fields):
    row=dict(time=time.time(),**fields);root=Path(root)
    write(root/'progress.json',row)
    with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)
