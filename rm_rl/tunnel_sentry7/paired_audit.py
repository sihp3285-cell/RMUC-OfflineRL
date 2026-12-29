"""Paired audit of episodes.json, independent of the simulator. Differences are B - A."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
import math
from pathlib import Path
from statistics import fmean, median


PAIR_KEY_FIELDS = ("suite", "opponent", "teammate", "side", "seed", "link")


def load_episodes(src):
    """Read an evaluation directory, JSON file, stream or iterable of records."""
    if isinstance(src, (str, Path)):
        path = Path(src)
        if path.is_dir():
            path /= "episodes.json"
        with path.open(encoding="utf-8") as stream:
            src = json.load(stream)
    elif hasattr(src, "read"):
        src = json.load(src)
    if isinstance(src, dict):
        src = src["episodes"]
    rows = list(src)
    if not all(isinstance(r, dict) and r.get("system") for r in rows):
        raise ValueError("expected episode objects with a system field")
    return rows


def make_paired_threshold_specs(base_specs, new_seed_base):
    """Produce one shared schedule for both runs, preserving all non-seed fields."""
    specs = [deepcopy(spec) for spec in base_specs]
    if type(new_seed_base) is not int or new_seed_base < 0:
        raise ValueError("new_seed_base must be a nonnegative integer")
    used = {int(s["seed"]) for s in specs}
    seed = new_seed_base
    for spec in specs:
        while seed in used:
            seed += 1
        spec["seed"] = seed
        seed += 1
    return specs


def _win(row):
    metrics = row.get("metrics", row)
    value = metrics["win"]
    if value not in (0, 1) or not metrics.get("finished", True):
        raise ValueError("expected a finished episode with binary win")
    return bool(value)


def _metric(row, name):
    fields = (name, {"stuck_cmd_s": "stuck", "damage_dealt": "dmg"}.get(name, name))
    for group in (row.get("diagnostics", {}) if name == "stuck_cmd_s" else {},
                  row.get("metrics", {}), row):
        for field in fields:
            if group.get(field) is not None:
                x = float(group[field])
                if not math.isfinite(x):
                    raise ValueError(f"nonfinite {name}")
                return x
    return None


def _exact_p(a, b):
    """Two-sided conditional binomial test on discordant pairs."""
    n = a + b
    if a == b:
        return 1.0
    return 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / (1 << n)


def _summary(keys, groups, fields):
    result = dict(paired_count=0, missing_in_a=[], missing_in_b=[], duplicate_keys=[],
                  both_win=0, both_loss=0, a_only_wins=0, b_only_wins=0, flips=[])
    differences = {"stuck_cmd_s": [], "damage_dealt": [], "deaths": []}
    for key in keys:
        identity = dict(zip(fields, key))
        a, b = groups[key]
        if not a:
            result["missing_in_a"].append(identity)
        if not b:
            result["missing_in_b"].append(identity)
        if len(a) > 1 or len(b) > 1:
            result["duplicate_keys"].append(dict(identity, count_a=len(a), count_b=len(b)))
        if len(a) != 1 or len(b) != 1:
            continue
        left, right = a[0], b[0]
        wa, wb = _win(left), _win(right)
        result["paired_count"] += 1
        if wa == wb:
            result["both_win" if wa else "both_loss"] += 1
        else:
            result["a_only_wins" if wa else "b_only_wins"] += 1
            result["flips"].append(dict(identity, winner=left["system"] if wa else right["system"],
                                        seed_a=left.get("seed"), seed_b=right.get("seed")))
        for name, values in differences.items():
            x, y = _metric(left, name), _metric(right, name)
            if x is not None and y is not None:
                values.append(y - x)
    n = result["paired_count"]
    result["is_complete_paired"] = n > 0 and n == len(keys)
    a_only, b_only = result["a_only_wins"], result["b_only_wins"]
    result["net_win_diff"] = b_only - a_only
    result["mcnemar_exact_p"] = _exact_p(a_only, b_only) if n else None
    result["deltas"] = {
        name: dict(count=len(values), mean=fmean(values) if values else None,
                   median=median(values) if values else None)
        for name, values in differences.items()
    }
    return result


def audit_paired_flips(records, sys_a, sys_b, match_seed=True):
    """Audit the observed union. Exclude every ambiguous key, never zip duplicates.

    Missing metrics are omitted pairwise with per-metric denominators. No observed
    union can detect a scheduled key missing from both systems.
    """
    if sys_a == sys_b:
        raise ValueError("select two distinct systems")
    fields = tuple(f for f in PAIR_KEY_FIELDS if match_seed or f != "seed")
    groups = defaultdict(lambda: ([], []))
    for row in records:
        system = row["system"]
        if system not in (sys_a, sys_b):
            continue
        key = tuple(row[f] for f in fields)
        if any(v is None or v == "" for v in key):
            raise ValueError(f"incomplete pair key: {key}")
        groups[key][int(system == sys_b)].append(row)
    keys = sorted(groups, key=repr)
    suites = defaultdict(list)
    for key in keys:
        suites[key[0]].append(key)
    return dict(_summary(keys, groups, fields), sys_a=sys_a, sys_b=sys_b,
                match_seed=match_seed, pair_key_fields=fields,
                by_suite={s: _summary(ks, groups, fields) for s, ks in suites.items()})


def render_paired_audit_markdown(audit):
    """Render the aggregate, suite breakdown, exceptions and discordant keys."""
    def fmt(value):
        return "—" if value is None else f"{value:.6g}"

    def cell(value):
        return str(value).replace("|", "&#124;").replace("\n", " ")

    lines = ["# 配对审计", "",
             f"A = {cell(audit['sys_a'])}，B = {cell(audit['sys_b'])}。差值均为 B − A。",
             "按种子配对。" if audit["match_seed"] else "**已忽略种子，无法确认同种子配对。**",
             "观测键全部一一配对。" if audit["is_complete_paired"] else
             "**配对不完整。统计仅包含两侧各出现一次的键。**",
             "各指标括号内为有效配对数。p 为双侧精确 McNemar 检验结果。", "",
             "|分组|配对|A 缺|B 缺|重复键|同胜|同负|仅 A 胜|仅 B 胜|净胜差|p|卡滞差均值/中位数 (s)|伤害差均值|阵亡差均值|",
             "|" + "---|" * 14]
    for name, r in [("全部", audit), *audit["by_suite"].items()]:
        cells = [name, r["paired_count"], len(r["missing_in_a"]), len(r["missing_in_b"]),
                 len(r["duplicate_keys"]), r["both_win"], r["both_loss"], r["a_only_wins"],
                 r["b_only_wins"], r["net_win_diff"], fmt(r["mcnemar_exact_p"])]
        for field, d in r["deltas"].items():
            value = fmt(d["mean"])
            if field == "stuck_cmd_s":
                value += "/" + fmt(d["median"])
            cells.append(f"{value} ({d['count']})")
        lines.append("|" + "|".join(map(cell, cells)) + "|")
    for key, title in (("missing_in_a", "A 缺局"), ("missing_in_b", "B 缺局"),
                       ("duplicate_keys", "重复键"), ("flips", "胜负互换局")):
        if audit[key]:
            lines.extend(["", "## " + title, ""])
            lines.extend("- " + cell(json.dumps(row, ensure_ascii=False)) for row in audit[key])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", help="episodes.json or run directory")
    parser.add_argument("--sys-a", required=True)
    parser.add_argument("--sys-b", required=True)
    parser.add_argument("--ignore-seed", action="store_true")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = audit_paired_flips(load_episodes(args.src), args.sys_a, args.sys_b,
                                match_seed=not args.ignore_seed)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(render_paired_audit_markdown(report), end="")
    return 0 if report["is_complete_paired"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
