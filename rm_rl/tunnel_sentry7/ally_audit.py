"""Offline teammate verification. Relative pool paths use the repository root."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
KEY = ("suite", "opponent", "side", "seed", "link")


def _read(src):
    if isinstance(src, (str, Path)):
        return json.loads(Path(src).read_text(encoding="utf-8"))
    return src


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_ally_registry(pool_src, root=None):
    """Keep the declared digest independent of the optional on-disk check."""
    base = Path(root) if root is not None else ROOT
    registry = {}
    for entry in _read(pool_src)["teammates"]:
        name = entry["id"]
        if not name or name in registry or not entry["source_path"]:
            raise ValueError(f"invalid or duplicate teammate: {name!r}")
        path = (base / entry["source_path"]).resolve()
        digest = entry.get("sha256") or _sha(path)
        registry[name] = dict(id=name, resolved_path=str(path), sha256=digest.lower())
    return registry


def audit_episode_teammates(episodes, registry, specs=None, verify_disk_sha256=False):
    """Check runtime records and, if supplied, one full schedule per observed system."""
    rows = list(_read(episodes))
    plan = None if specs is None else list(_read(specs))
    fields = [k for k in KEY if plan and any(k in s for s in plan)]

    def key(row):
        return tuple(row.get(k) for k in fields)

    expected = {}
    seen = Counter()
    errors = dict(mismatches=[], missing_fields=[], unknown_ids=[], spec_mismatches=[])
    for spec in plan or []:
        k = key(spec)
        if k in expected or None in k or not spec.get("teammate"):
            errors["spec_mismatches"].append(dict(reason="invalid or duplicate spec", spec=spec))
        expected[k] = spec.get("teammate")
    for row in rows:
        seen[row.get("system"), key(row)] += 1

    disk = {}
    checks = []
    for index, row in enumerate(rows):
        system, k, name = row.get("system"), key(row), row.get("teammate")
        actual = (row.get("metrics") or {}).get("teammate")
        scheduled = row.get("scheduled_ally_path")
        digest = row.get("ally_sha256")
        info = dict(index=index, system=system, seed=row.get("seed"), teammate=name)
        problems = []

        def flag(category, message):
            problems.append(message)
            errors[category].append(dict(info, reason=message))

        for field, value in (("teammate", name), ("metrics.teammate", actual),
                             ("scheduled_ally_path", scheduled), ("ally_sha256", digest)):
            if not isinstance(value, str) or not value.strip():
                flag("missing_fields", field)
        if plan is not None:
            if k not in expected or expected[k] != name or seen[system, k] != 1:
                flag("spec_mismatches", f"key={k}, expected={expected.get(k)}, count={seen[system, k]}")
        entry = registry.get(name)
        if name and not entry:
            flag("unknown_ids", f"unknown teammate {name}")
        if entry:
            path = Path(entry["resolved_path"]).resolve()
            for field, value in (("scheduled_ally_path", scheduled), ("metrics.teammate", actual)):
                if isinstance(value, str) and value and Path(value).resolve() != path:
                    flag("mismatches", f"{field}={value}, expected={path}")
            ref = entry["sha256"].lower()
            if isinstance(digest, str) and digest and digest.lower() != ref:
                flag("mismatches", f"ally_sha256={digest}, expected={ref}")
            if verify_disk_sha256:
                if path not in disk:
                    try:
                        disk[path] = _sha(path)
                    except OSError as exc:
                        disk[path] = str(exc)
                if disk[path] != ref:
                    flag("mismatches", f"disk {path}={disk[path]}, expected={ref}")
        checks.append(dict(info, actual_path=actual, scheduled_path=scheduled,
                           opponent=row.get("opponent"), side=row.get("side"),
                           ok=not problems, problems=problems))
    if plan is not None:
        for system in {row.get("system") for row in rows} or {None}:
            for k in expected:
                if not seen[system, k]:
                    errors["spec_mismatches"].append(dict(system=system, reason=f"missing episode {k}"))
    return dict(total=len(rows), ok_count=sum(c["ok"] for c in checks),
                all_ok=bool(rows) and not any(errors.values()), checks=checks, **errors)


def render_ally_audit_markdown(audit):
    def cell(value):
        return str(value).replace("|", "&#124;").replace("\n", " ")

    lines = ["# 队友加载核验", "",
             f"{'PASS' if audit['all_ok'] else 'FAIL'} · {audit['ok_count']}/{audit['total']} 局通过",
             "", "|系统|种子|对手|阵营|排期队友|排期路径|实际路径|核验|", "|---|" + "---|" * 7]
    for c in audit["checks"]:
        values = [c[k] for k in ("system", "seed", "opponent", "side", "teammate",
                                  "scheduled_path", "actual_path")]
        values.append("OK" if c["ok"] else " / ".join(c["problems"]))
        lines.append("|" + "|".join(map(cell, values)) + "|")
    for error in audit["spec_mismatches"]:
        lines.append("\n- " + cell(json.dumps(error, ensure_ascii=False)))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episodes", type=Path, help="episodes.json or run directory")
    parser.add_argument("--pool", required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--specs")
    parser.add_argument("--verify-disk", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    path = args.episodes
    if path.is_dir():
        path = path / "episodes.json"
    try:
        registry = resolve_ally_registry(args.pool, args.root)
        audit = audit_episode_teammates(path, registry, args.specs, args.verify_disk)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"ally audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(audit, ensure_ascii=False, indent=2) if args.json
          else render_ally_audit_markdown(audit), end="\n" if args.json else "")
    return 0 if audit["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
