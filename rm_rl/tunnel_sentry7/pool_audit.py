"""Validate league manifests without importing or running strategies."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("opponents", "teammates")


def audit_pool(pool, base_pool=None, root=ROOT):
    errors = []

    def index(data, label):
        result = {}
        for role in ROLES:
            rows = data.get(role) if isinstance(data, dict) else None
            entries = result[role] = {}
            paths, hashes = {}, {}
            if not isinstance(rows, list) or not rows:
                errors.append(f"{label}.{role}: empty or invalid list")
                continue
            for i, item in enumerate(rows):
                where = f"{label}.{role}[{i}]"
                if not isinstance(item, dict) or not all(
                    isinstance(item.get(k), str) and item[k].strip()
                    for k in ("id", "source_path", "sha256")
                ):
                    errors.append(f"{where}: missing id/source_path/sha256")
                    continue
                name = item["id"]
                if name in entries or name != name.strip():
                    errors.append(f"{where}: duplicate or invalid id {name!r}")
                entries[name] = item
                try:
                    path = (Path(root) / item["source_path"]).resolve(strict=True)
                    if not path.is_file():
                        raise ValueError(f"not a file: {path}")
                    digest = hashlib.sha256(path.read_bytes()).hexdigest()
                except (OSError, ValueError, RuntimeError) as exc:
                    errors.append(f"{where} {name}: {exc}")
                    continue
                if path in paths:
                    errors.append(f"{where} {name}: duplicate path with {paths[path]}")
                paths[path] = name
                if digest != item["sha256"]:
                    errors.append(f"{where} {name}: sha256 mismatch")
                if role == "opponents" and digest in hashes:
                    errors.append(f"{where} {name}: duplicate sha256 with {hashes[digest]}")
                hashes[digest] = name
        return result

    current = index(pool, "pool")
    added = {}
    if base_pool is not None:
        base = index(base_pool, "base")
        for role in ROLES:
            for name, item in base[role].items():
                if current[role].get(name) != item:
                    errors.append(f"{role}: missing or changed base entry {name}")
            added[role] = sorted(current[role].keys() - base[role].keys())
        # Rotation and link conditions are indexed by opponent position.
        old = list(base["opponents"])
        if list(current["opponents"])[:len(old)] != old:
            errors.append("opponents: preserve base order and append new entries")
    return dict(all_ok=not errors, counts={k: len(v) for k, v in current.items()},
                added=added, errors=errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True, type=Path)
    parser.add_argument("--base-pool", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    try:
        pool = json.loads(args.pool.read_bytes())
        base = json.loads(args.base_pool.read_bytes()) if args.base_pool else None
        if args.base_pool and not isinstance(base, dict):
            raise ValueError("invalid base pool")
        result = audit_pool(pool, base, args.root)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(not result["all_ok"])


if __name__ == "__main__":
    raise SystemExit(main())
