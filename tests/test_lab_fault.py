import tempfile
import unittest
from pathlib import Path

from lab_fault import simulate, split_runs, experiment, FEATURES


class LabFaultTests(unittest.TestCase):
    def test_simulation_reproducible(self):
        a = simulate(seed=10, runs=40)
        b = simulate(seed=10, runs=40)
        self.assertTrue(a.equals(b))
        self.assertEqual(len(a), 40 * 16)
        self.assertFalse(a[FEATURES].isna().any().any())
        self.assertTrue((a.loc[a.scenario == "normal", "is_fault"] == 0).all())

    def test_group_split_no_overlap(self):
        data = simulate(runs=40)
        train, test = split_runs(data)
        self.assertFalse(set(train.run_id) & set(test.run_id))
        self.assertEqual(len(train) + len(test), len(data))
        self.assertEqual(set(train.scenario), set(test.scenario))

    def test_experiment_artifacts_and_accounting(self):
        with tempfile.TemporaryDirectory() as output:
            result = experiment(output, runs=40)
            for name in ("metrics.json", "heldout_predictions.csv", "evaluation.png"):
                self.assertGreater((Path(output) / name).stat().st_size, 0)
            m = result["random_forest"]
            self.assertEqual(sum(m[k] for k in ("true_negative", "false_positive",
                                                "false_negative", "true_positive")),
                             result["test_windows"])
            self.assertTrue(0 <= m["f1"] <= 1)
