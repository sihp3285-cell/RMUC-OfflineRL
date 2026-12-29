"""Arena-1 simulator compatibility audit. Never infer a target from aim."""
import hashlib
import math
from collections import Counter
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[2] / "arena_ref/arena-1.0.0/app/examples/2027"
RESERVED_HASHES = {'gemini4_neon':'2fce39e80a824b69896bcb9c58fc730eee58bdcd96465df7319567e31766fd16',
          'claude_opus56_blitz':'6a15b038f132143f9e791edda59a41e50f13e2ee4b02185496b8d5153681e7a4'}
HOLDOUT = set(RESERVED_HASHES)


def profile(path):
    path = Path(path).resolve()
    if not path.is_relative_to(EXAMPLES):
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() in RESERVED_HASHES.values():
            raise ValueError("Reserved for independent evaluation")
        return "legacy"
    if path.parent.name in HOLDOUT:
        raise ValueError("Reserved for independent evaluation")
    if path != EXAMPLES / "gpt63_astra_persistent/strategy.py":
        raise ValueError("Unregistered Arena-1 example")
    return "action"


def audit_frame(obs, commands, ranges, counts):
    own = {str(r["slot"]): r for r in obs["robots"] if r["team"] == obs["team"]}
    targets = [r for r in obs.get("enemies", []) if r.get("alive", True)
               and str(r.get("slot")) != "6" and r.get("role") != "aerial"]
    for key in ("bases", "outposts"):
        targets.extend(dict(v, id=(key, team)) for team, v in obs.get(key, {}).items() if team != obs["team"])
    result = {}
    for slot, raw in commands.items():
        cmd = dict(raw)
        target = cmd.pop("_audit_target_id", None)
        result[slot] = cmd
        robot = own.get(str(slot))
        if not cmd.get("fire") or (robot and robot.get("role") == "aerial"):
            continue
        matches = [t for t in targets if target is not None and t.get("id") == target]
        status = "unknown"
        if target == ("rune", obs["team"]):
            # Separate objective requests, preserving the previous veto.
            status = "rune_blocked"
        elif robot and len(matches) == 1:
            other = matches[0]
            distance = math.hypot(*(robot[k]-other[k] for k in ("x", "y")))
            if math.isfinite(distance):
                status = "allowed" if distance <= ranges.get(int(slot), 7.) else "outside"
        counts[status] += 1
        if status != "allowed":
            cmd["fire"] = False
            counts["changed"] += 1
    return result


def install(runner, ranges):
    original = runner.act
    runner.action_counts = Counter()

    sources = {}

    def trace(fn, kind):
        def call(robot, ctx, *args, **kwargs):
            result = fn(robot, ctx, *args, **kwargs)
            if result and result.get("fire"):
                if kind == "weapon":
                    lock = ctx.state["locks"][robot["id"]]
                    if lock["since"] != ctx.time:
                        return result
                    target = lock["id"]
                elif kind == "rune":
                    target = (kind, ctx.team)
                else:
                    target = ("outposts" if fn.__name__ == "artillery" and not ctx.open else kind, ctx.enemy)
                key = (str(robot["slot"]), result["aim"], result["pitch"])
                sources.setdefault(key, set()).add(target)
            return result
        return call

    module = getattr(runner, "module", None)
    if module is not None:
        for name, kind in (("opening_rune", "rune"), ("rune_aim", "rune"),
                           ("weapon", "weapon"), ("base_fire", "bases"),
                           ("breach_shot", "outposts"), ("artillery", "bases")):
            if callable(getattr(module, name, None)):
                setattr(module, name, trace(getattr(module, name), kind))

    def checked(obs, state):
        sources.clear()
        commands, updated = original(obs, state)
        tagged = {}
        locks = (updated or {}).get("locks", {})
        for slot, cmd in commands.items():
            tagged[slot] = dict(cmd)
            if module is not None:
                ids = sources.get((str(slot), cmd.get("aim"), cmd.get("pitch")), set())
                if len(ids) == 1:
                    tagged[slot]["_audit_target_id"] = next(iter(ids))
                continue
            lock = locks.get(f"{obs['team']}-{slot}")
            if (lock and lock.get("since") == obs["time"]
                    and lock.get("aim") == cmd.get("aim")
                    and lock.get("pitch") == cmd.get("pitch")):
                tagged[slot]["_audit_target_id"] = lock["id"]
        return audit_frame(obs, tagged, ranges, runner.action_counts), updated

    runner.act = checked
