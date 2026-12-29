"""Offline motion observations. Contact and displacement alone do not establish cause."""
import argparse
import gzip
import json
import math
from collections import Counter
from pathlib import Path

LABELS = {"idle": "零指令或刹车", "blocked": "有指令但近乎静止",
          "oscillation": "局部往返", "mixed": "混合或证据不足"}


def summarize(groups):
    start, end = groups[0]["before"], groups[-1]["after"]
    net = math.dist(start["xy"], end["xy"])
    path = 0.
    counts, contacts = Counter(), Counter()
    for g in groups:
        cmd = g["command"]
        move = cmd.get("move")
        dist = g["displacement_m"]
        path += dist
        contact = g["after"].get("contact")
        contacts["true" if contact is True else "false" if contact is False else "unknown"] += 1
        if cmd.get("brake") or (move is not None and math.hypot(*move) <= 1e-3):
            counts["idle"] += 1
        elif move is not None and dist <= 1e-3:
            counts["blocked"] += 1
    n = len(groups)
    kind = "mixed"
    if path >= 0.30 and net <= 0.1 * path:
        kind = "oscillation"
    elif counts["idle"] >= .8 * n:
        kind = "idle"
    elif counts["blocked"] >= .8 * n:
        kind = "blocked"
    return dict(start_s=start["time"], end_s=end["time"], duration_s=end["time"]-start["time"],
                anchor_xy=start["xy"], groups=n, kind=kind, path_m=path, net_m=net,
                idle_groups=counts["idle"], blocked_groups=counts["blocked"],
                contact_fraction={k: contacts[k]/n for k in ("true", "false", "unknown")})


def audit_rows(rows, min_s=10., radius=.15, max_dt=.15):
    """Non-overlapping windows anchored at the first position, in raw arena metres."""
    windows, pending = [], []
    total = missing = breaks = 0

    def flush():
        if pending and pending[-1]["after"]["time"] - pending[0]["before"]["time"] >= min_s-1e-8:
            windows.append(summarize(pending))
        pending.clear()

    for row in rows:
        groups = row.get("trace", row).get("motion_groups")
        if not groups:
            missing += 1
            flush()
            continue
        for g in groups:
            total += 1
            a, b = g["before"], g["after"]
            dt = b["time"] - a["time"]
            if (not a["alive"] or not b["alive"] or not 0 < dt <= max_dt+1e-8
                    or not math.isclose(dt, g["dt"], abs_tol=1e-7)):
                breaks += 1
                flush()
                continue
            if pending:
                prev = pending[-1]["after"]
                if (abs(prev["time"]-a["time"]) > 1e-7 or math.dist(prev["xy"], a["xy"]) > 1e-6):
                    breaks += 1
                    flush()
                elif math.dist(pending[0]["before"]["xy"], b["xy"]) > radius:
                    flush()
            if math.dist(a["xy"], b["xy"]) <= radius or pending:
                pending.append(g)
    flush()
    return dict(groups=total, missing_rows=missing, breaks=breaks, windows=windows)


def render(report):
    p = report["settings"]
    lines = ["# 停滞观测", f"起点半径 {p['radius']} m，至少 {p['min_s']} s，单组上限 {p['max_dt']} s。",
             "接触按组末快照计数。现象不能直接证明碰撞或寻路故障。"]
    for r in report["files"]:
        lines += [f"### {r['file']}", f"共 {r['groups']} 组，缺记录 {r['missing_rows']} 行，长停留 {len(r['windows'])} 段。"]
        if not r["windows"]:
            continue
        lines += ["|起止 s|时长 s|现象|路程/净位移 m|接触 是/否/未知|", "|---|---|---|---|---|"]
        for w in r["windows"]:
            fractions = "/".join(f"{v:.1%}" for v in w["contact_fraction"].values())
            lines.append(f"|{w['start_s']:.2f}–{w['end_s']:.2f}|{w['duration_s']:.2f}|"
                         f"{LABELS[w['kind']]}|{w['path_m']:.3f}/{w['net_m']:.3f}|{fractions}|")
    return "\n\n".join(lines[:3]) + "\n\n" + "\n".join(lines[3:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--min-s", type=float, default=10.)
    parser.add_argument("--radius", type=float, default=.15)
    parser.add_argument("--max-dt", type=float, default=.15)
    args = parser.parse_args()
    settings = dict(min_s=args.min_s, radius=args.radius, max_dt=args.max_dt)
    if not all(math.isfinite(v) and v > 0 for v in settings.values()):
        parser.error("阈值须为有限正数")
    paths = sorted(args.src.rglob("trace.jsonl.gz")) if args.src.is_dir() else [args.src]
    if not paths:
        parser.error("未找到 trace.jsonl.gz")
    files = []
    for path in paths:
        try:
            with gzip.open(path, "rt", encoding="utf8") as stream:
                result = audit_rows((json.loads(line) for line in stream if line.strip()), **settings)
        except (OSError, EOFError, KeyError, TypeError, ValueError) as exc:
            parser.error(f"{path}: {exc}")
        files.append(dict(file=str(path), **result))
    report = dict(settings=settings, files=files)
    print(json.dumps(report, ensure_ascii=False) if args.json else render(report))
    return int(any(not r["groups"] or r["missing_rows"] for r in files))


if __name__ == "__main__":
    raise SystemExit(main())
