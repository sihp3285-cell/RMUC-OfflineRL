"""Exact episode reuse within a signed schedule, never across pools or runtimes."""
import hashlib
import json
from pathlib import Path

from rm_rl.continuous_tasks.common import digest


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def index_rows(specs, systems, rows):
    expected = {(name, sp["seed"]): sp for name in systems for sp in specs}
    result = {}
    for row in rows:
        key = (row["system"], row["seed"])
        if key not in expected or key in result:
            raise ValueError("unexpected or duplicate cached episode")
        if any(row[k] != expected[key][k] for k in ("suite","opponent","teammate","side","link")):
            raise ValueError("episode identity differs from schedule")
        result[key] = row
    if len(result) != len(specs) * len(systems):
        raise ValueError("incomplete cache")
    return result


def reuse(directory, context, weights, specs):
    root = Path(directory)
    record = json.loads((root / "cache.json").read_bytes())
    for name in ("manifest", "specs", "episodes"):
        if digest(root / (name + ".json")) != record[name]:
            raise ValueError("changed cached " + name)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if manifest["reuse_context"] != context:
        raise ValueError("different pool, runtime, seed or schedule")
    prior = json.loads((root / "specs.json").read_bytes())
    rows = index_rows(prior, manifest["systems"], json.loads((root / "episodes.json").read_bytes()))
    hits = {}
    for name, identity in weights.items():
        if manifest["reuse_weights"].get(name) != identity:
            continue
        for sp in specs:
            key = (name, sp["seed"])
            if sp not in prior:
                continue
            row = rows[key]
            path, sha = context["allies"][sp["teammate"]]
            if (row["scheduled_ally_path"] != path or row["ally_sha256"] != sha
                    or digest(Path(path)) != sha or not row["metrics"]["finished"]
                    or digest(Path(row["trace_path"])) != row["trace_sha256"]):
                raise ValueError("invalid cached ally, completion or trace")
            hits[key] = row
    return hits


def seal(root):
    record = {name: digest(root / (name + ".json")) for name in ("manifest", "specs", "episodes")}
    (root / "cache.json").write_text(json.dumps(record, sort_keys=True))
