"""Check the frame counts of a local viz replay."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("replay", type=Path)
path = parser.parse_args().replay
try:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data["meta"]["T"]
    robots = data["robots"]
    if type(frames) is not int or frames <= 0 or not isinstance(robots, list) or not robots:
        raise ValueError("expected positive meta.T and nonempty robots array")
except (OSError, ValueError, KeyError, TypeError) as exc:
    parser.error(str(exc))

issues = []
for index, robot in enumerate(robots):
    for axis in ("x", "y"):
        values = robot.get(axis) if isinstance(robot, dict) else None
        if not isinstance(values, list) or len(values) != frames:
            actual = len(values) if isinstance(values, list) else "missing or invalid"
            issues.append(f"robots[{index}].{axis} expected={frames} actual={actual}")
print(f"{path} frames={frames} robots={len(robots)} issues={len(issues)}")
for issue in issues:
    print(issue)
raise SystemExit(int(bool(issues)))
