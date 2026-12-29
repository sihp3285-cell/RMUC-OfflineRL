import gzip
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rm_rl.tunnel_sentry7.motion_audit import audit_rows


def sample(i, x=0, y=0, move=(1, 0), brake=False):
    return dict(before=dict(time=i/10, xy=[x, 0], alive=True),
                after=dict(time=(i+1)/10, xy=[y, 0], alive=True),
                dt=.1, displacement_m=abs(y-x), command=dict(move=move, brake=brake))


def windows(groups):
    return audit_rows([dict(motion_groups=groups)])["windows"]


class MotionAudit(unittest.TestCase):
    def test_idle(self):
        groups = [sample(i, brake=True) if i%2 else sample(i, move=[0, 0]) for i in range(100)]
        self.assertEqual(windows(groups)[0]["kind"], "idle")
        self.assertFalse(windows(groups[:-1]))

    def test_nonzero_and_contact(self):
        groups = [sample(i) for i in range(100)]
        for i, g in enumerate(groups[:75]):
            g["after"]["contact"] = i < 25
        w, = windows(groups)
        self.assertEqual(w["kind"], "blocked")
        self.assertEqual(w["contact_fraction"], {"true": .25, "false": .5, "unknown": .25})

    def test_motion(self):
        w, = windows([sample(i, i%2*.05, (i+1)%2*.05) for i in range(100)])
        self.assertEqual(w["kind"], "oscillation")
        self.assertAlmostEqual(w["path_m"], 5.)
        self.assertFalse(windows([sample(i, i*.01, (i+1)*.01) for i in range(200)]))
        self.assertEqual(windows([sample(i, move=None) for i in range(100)])[0]["kind"], "mixed")

    def test_breaks(self):
        groups = [sample(i) for i in range(120)]
        self.assertFalse(windows(groups[:60]+groups[61:]))
        self.assertFalse(windows(groups[:60]+groups[:60]))
        groups[59]["after"]["alive"] = groups[60]["before"]["alive"] = False
        self.assertFalse(windows(groups))
        jump = sample(60)
        jump["after"]["time"] = 20
        jump["dt"] = 14
        self.assertFalse(windows([jump]))

    def test_cli(self):
        cmd = [sys.executable, "-B", "-m", "rm_rl.tunnel_sentry7.motion_audit"]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"trace.jsonl.gz"
            with gzip.open(path, "wt") as f:
                for i in range(100):
                    print(json.dumps(dict(motion_groups=[sample(i)])), file=f)
            self.assertIn("近乎静止", subprocess.check_output(cmd+[d], text=True))
            result = json.loads(subprocess.check_output(cmd+[str(path), "--json"]))
            self.assertEqual(result["files"][0]["windows"][0]["duration_s"], 10.)
            with gzip.open(path, "wt") as f:
                print("{}", file=f)
            proc = subprocess.run(cmd+[d, "--json"], capture_output=True, text=True)
            self.assertEqual(proc.returncode, 1)
            self.assertEqual(json.loads(proc.stdout)["files"][0]["missing_rows"], 1)
