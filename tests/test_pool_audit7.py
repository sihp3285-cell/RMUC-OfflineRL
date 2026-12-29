import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from rm_rl.tunnel_sentry7.pool_audit import audit_pool


class PoolAudit(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = self.entry("a", b"one")
        self.b = self.entry("b", b"two")
        self.base = dict(opponents=[self.a], teammates=[self.a])
        self.pool = dict(opponents=[self.a, self.b], teammates=[self.a])

    def entry(self, name, data):
        path = self.root / name / "strategy.py"
        path.parent.mkdir()
        path.write_bytes(data)
        return dict(id=name, source_path=str(path.relative_to(self.root)),
                    sha256=hashlib.sha256(data).hexdigest())

    def test_superset(self):
        r = audit_pool(self.pool, self.base, self.root)
        self.assertTrue(r["all_ok"], r)
        self.assertEqual(r["added"]["opponents"], ["b"])
        for role in ("opponents", "teammates"):
            for change in ([], [dict(self.a, tier="changed")], [self.b, self.a] if role == "opponents" else [self.b]):
                pool = dict(self.pool, **{role: change})
                self.assertFalse(audit_pool(pool, self.base, self.root)["all_ok"])

    def test_id_path_and_disk(self):
        (self.root/"alias").symlink_to(self.root/"a", target_is_directory=True)
        for role in ("opponents", "teammates"):
            for row in (dict(self.b, id="a"), dict(self.a, id="alias", source_path="alias/strategy.py"),
                        dict(self.b, source_path="missing"), dict(self.b, sha256="wrong"), {}):
                pool = dict(self.pool, **{role: [self.a, row]})
                self.assertFalse(audit_pool(pool, root=self.root)["all_ok"])

    def test_copy_and_tamper(self):
        self.pool["opponents"].append(self.entry("c", b"one"))
        self.assertIn("duplicate sha256", str(audit_pool(self.pool, root=self.root)["errors"]))
        (self.root/self.a["source_path"]).write_bytes(b"changed")
        self.assertFalse(audit_pool(self.base, root=self.root)["all_ok"])

    def test_cli(self):
        base, pool = self.root/"base.json", self.root/"pool.json"
        base.write_text(json.dumps(self.base))
        cmd = [sys.executable, "-B", "-m", "rm_rl.tunnel_sentry7.pool_audit",
               "--pool", str(pool), "--base-pool", str(base), "--root", str(self.root)]
        for data, code in ((self.pool, 0), ({}, 1)):
            pool.write_text(json.dumps(data))
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(result.returncode, code, result.stderr)
            self.assertEqual(json.loads(result.stdout)["all_ok"], not code)
