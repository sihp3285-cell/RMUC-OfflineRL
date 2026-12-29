import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.arena import eval_tunnel_sentry7 as ev


class ScreenTest(unittest.TestCase):
    def test_full_subset(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ckpt = root / "test.pt"
            ckpt.write_bytes(b"mock")
            pool = ev.ROOT / "configs/league/pool_2773_v4.json"
            args = ["eval", "--out", str(root), "--ckpt", str(ckpt), "--systems",
                    "tunnel_forward_v1", "--mode", "full", "--screen36",
                    "--pool", str(pool), "--seed-base", "30071000"]
            with patch("sys.argv", args), patch.object(ev,"ProcessPoolExecutor",side_effect=StopIteration):
                with self.assertRaises(StopIteration):
                    ev.main()
            actual = json.loads((root / "specs.json").read_bytes())
            full = ev.build_eval_specs(json.loads(pool.read_bytes()), "full", 30071000)
            self.assertEqual(len(full),72)
            self.assertEqual(len(actual),36)
            self.assertTrue(all(s in full for s in actual))
            self.assertEqual(sum(s["side"]=="red" for s in actual),18)
            self.assertEqual(len({s["seed"] for s in actual}),36)
            self.assertEqual(actual[-20:],full[-20:])
            print("Allies", len({s["teammate"] for s in actual}))
