"""Run from repo root with PYTHONPATH=. before evaluating either policy."""
import ast
import json
from pathlib import Path

from scripts.arena.eval_tunnel_sentry7 import build_eval_specs, digest
from rm_rl.league_v2.pool import resolve_strategy_path

POOL = Path("configs/league/pool_2773_blind_20261229.json")
SOURCE = Path("rm_runs/eval_2773_r5_v4_full72_s30071000_20261229/manifest.json")
OUTPUT = Path("configs/league/blind_197_lock.json")
EXPECTED = {
    "tunnel_forward_v1": ["e55c4d79b1b764634b3a29e9a58d38fa892f782fd72bdf6bc3bc92d500f7cf28", "legacy"],
    "r2_minibatch_final": ["d72d7c42094d2bf92650835f3bfc8287cbcef26ed5d3024a746a3398a7c98975", "scoped"],
}


def members(pool):
    return pool["opponents"] + pool["teammates"]


def lock(pool):
    previous = json.loads(SOURCE.read_bytes())
    for name, expected in EXPECTED.items():
        path = previous["baseline"] if name == "tunnel_forward_v1" else previous["candidates"][name]
        if digest(Path(path)) != expected[0] or previous["reuse_weights"][name] != expected:
            raise ValueError(name)
    if (len(pool["opponents"]), len(pool["teammates"])) != (12, 4):
        raise ValueError("expected 12 opponents and 4 allies")
    ids, hashes, trees = set(), set(), set()
    for version in (2, 3, 4):
        for r in members(json.loads(Path(f"configs/league/pool_2773_v{version}.json").read_bytes())):
            ids.add(r["id"])
            hashes.add(r["sha256"])
            trees.add(ast.dump(ast.parse(Path(resolve_strategy_path(r["source_path"])).read_bytes())))
    for row in members(pool):
        p = Path(resolve_strategy_path(row["source_path"]))
        tree = ast.dump(ast.parse(p.read_bytes()))
        if (row["id"] in ids or row["sha256"] in hashes or tree in trees
                or digest(p) != row["sha256"]):
            raise ValueError("duplicate or mismatched strategy: " + row["id"])
        ids.add(row["id"])
        hashes.add(row["sha256"])
        trees.add(tree)
    return dict(seed_base=41071000, weights=EXPECTED, specs=build_eval_specs(pool,"full",41071000),
                contract=digest(Path("docs/blind_197.md")), pool=digest(POOL),
                evaluation=digest(Path("scripts/arena/eval_tunnel_sentry7.py")))


if __name__ == "__main__":
    data = lock(json.loads(POOL.read_bytes()))
    with OUTPUT.open("x") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)
    print(OUTPUT, digest(OUTPUT))
