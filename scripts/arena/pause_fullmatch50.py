"""Stop only the verified fullmatch50 process tree; keep completed matches."""
import fcntl,json,os,signal,time
from pathlib import Path
ROOT=Path('/home/delphine/rm/RMUC-OfflineRL-main');out=ROOT/'rm_runs/radar27_continuous_fullmatch50'
# The coordinator PID was observed from the live process inventory.
pid=76669
try:
 argv=Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
 text=b' '.join(argv).decode()
except FileNotFoundError:text=''
terminated=[]
if text:
 if 'scripts/arena/evaluate_continuous_fullmatch.py' not in text or 'configs/radar/continuous_fullmatch50.json' not in text:
  raise SystemExit('Coordinator identity mismatch; no process signalled')
 if Path(f'/proc/{pid}/cwd').resolve()!=ROOT:raise SystemExit('Working directory mismatch')
 parents={}
 for f in Path('/proc').glob('[0-9]*/status'):
  try:parents[int(f.parent.name)]=int(next(x for x in f.read_text().splitlines() if x.startswith('PPid:')).split()[1])
  except (OSError,ValueError,StopIteration):pass
 tree={pid}
 while True:
  expanded=tree|{p for p,parent in parents.items() if parent in tree}
  if expanded==tree:break
  tree=expanded
 try:os.kill(pid,signal.SIGSTOP)
 except ProcessLookupError:pass
 for p in sorted(tree-{pid},reverse=True):
  try:os.kill(p,signal.SIGTERM);terminated.append(p)
  except ProcessLookupError:pass
 try:os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT);terminated.append(pid)
 except ProcessLookupError:pass
 time.sleep(1)
 for p in tree:
  try:
   state=Path(f'/proc/{p}/status').read_text()
   if '\nState:\tZ' not in state:os.kill(p,signal.SIGKILL)
  except (OSError,ProcessLookupError):pass
 time.sleep(.3)
rows=[]
for f in out.glob('*/*/*.json'):
 r=json.loads(f.read_text())
 if 'policy' in r and 'fingerprint' in r:rows.append(r)
manifest=json.loads((out/'manifest.json').read_text())
assert all(r['fingerprint']==manifest['fingerprint'] for r in rows)
from collections import Counter
progress=dict(status='paused_by_user',completed=len(rows),total=50,by_policy=dict(Counter(r['policy'] for r in rows)),workers=manifest['config']['workers'],updated=time.time(),reason='User requested pause at the ten-minute deadline. Completed full matches retained; incomplete matches are excluded and restart on resume.')
(out/'results.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n');(out/'progress.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2)+'\n')
with (out/'run.lock').open() as f:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
(out/'pause_receipt.json').write_text(json.dumps(dict(progress=progress,terminated_pids=terminated,training_or_other_processes_signalled=False),indent=2)+'\n')
print(json.dumps(progress,ensure_ascii=False));print('Run lock released; selected process tree stopped')
