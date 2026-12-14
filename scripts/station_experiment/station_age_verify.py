"""Repeat discordant quartets in a separate directory, checking every metric."""
from concurrent.futures import ProcessPoolExecutor
from . import station_age_test as test
from .cases import read,write
from unittest.mock import patch
ROOT=test.OUT
CHECK=ROOT/'replication'

def repeat(path):
    row=read(path)
    with patch.object(test,'OUT',CHECK):
        test.paired((row['i'],row['j']))
    assert read(CHECK/path.name)==row
    return path.name

if __name__=='__main__':
    CHECK.mkdir(exist_ok=True)
    cases=[p for p in sorted(ROOT.glob('26*-*.json')) if len({a['passed'] for a in read(p)['rows'].values()})>1]
    todo=[p for p in cases if not (CHECK/p.name).exists()]
    with ProcessPoolExecutor(6) as pool:
        print(len(list(pool.map(repeat,todo))),flush=True)
    assert all(read(p)==read(CHECK/p.name) for p in cases)
    write(CHECK/'verified.json',dict(verified=[p.name for p in cases]))
