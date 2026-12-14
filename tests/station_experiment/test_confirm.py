import unittest

from scripts.station_experiment.confirm import METHODS, summarize


class ConfirmationTests(unittest.TestCase):
    def make_data(self):
        rows, cases = [], []
        for seed, group in enumerate(("near", "mid", "far")):
            for side in ("red", "blue"):
                key = f"{seed}-{side}"
                cases.append(dict(seed=seed, key=key, group=group))
                for arm in METHODS:
                    passed = arm == "direct" or (group == "far" and arm == "selector")
                    rows.append(dict(key=key, arm=arm, startup=dict(band=group), passed=passed,
                                     completion_s=3. if passed else None))
        return rows, cases

    def test_comparison_uses_received_band_and_pairs_mirrors(self):
        result = summarize(*self.make_data())
        self.assertEqual(result["all"]["distance"]["passed"], 4)
        self.assertEqual(result["all"]["selector"]["passed"], 2)
        self.assertEqual(result["all"]["paired"]["negative"], 2)
        self.assertEqual(result["all"]["paired"]["positive"], 1)
        self.assertFalse(result["passes_gate"])

    def test_reject_different_starts(self):
        rows, cases = self.make_data()
        rows[0]["startup"]["band"] = "far"
        with self.assertRaisesRegex(ValueError, "startup"):
            summarize(rows, cases)

    def test_reject_missing_arm(self):
        rows, cases = self.make_data()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            summarize(rows[1:], cases)
