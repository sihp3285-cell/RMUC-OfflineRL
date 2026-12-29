"""Exercise actual manifest construction without launching simulation workers."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.arena import eval_tunnel_sentry7 as evaluation


class ManifestTest(unittest.TestCase):
    def test_planner_bytes_change_signature(self):
        source = evaluation.ROOT / "rm_rl/tunnel_sentry7/tunnel_planner.py"
        digest = evaluation.digest
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            planner = root / "tunnel_planner.py"
            ckpt = root / "mock.pt"
            ckpt.write_bytes(b"fixed")
            args = ["eval", "--out", tmp, "--ckpt", str(ckpt), "--systems", "tunnel_forward_v1"]
            signatures = []
            for content in (b"a", b"b"):
                planner.write_bytes(content)
                with patch("sys.argv", args), patch.object(
                    evaluation, "digest", side_effect=lambda p: digest(planner if p == source else p)
                ), patch.object(evaluation, "ProcessPoolExecutor", side_effect=StopIteration):
                    with self.assertRaises(StopIteration):
                        evaluation.main()
                manifest = json.loads((root / "manifest.json").read_bytes())
                self.assertEqual(manifest["hashes"][str(source)], digest(planner))
                signatures.append(manifest["signature"])
            self.assertNotEqual(*signatures)
