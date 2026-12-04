"""
Test Suite for the C-MAPSS Multi-Subset Benchmark (`tests.test_subset_benchmark`)
-------------------------------------------------------------------------------
Validates (synthetic data, no NASA files needed):
1. Operating conditions are assigned from rounded settings.
2. Per-condition normalisation uses training statistics only and removes
   condition offsets; unseen conditions map to the nearest training condition.
3. PHM08 score penalises late predictions more than early ones.
4. End-to-end: official-protocol evaluation scores exactly one prediction per
   test engine, at its last cycle, for both targets.
"""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.make_dataset import COLUMN_NAMES
from src.models.subset_benchmark import (
    ConditionNormalizer,
    condition_key,
    evaluate_subset,
    phm08_score,
    regression_metrics,
)

CONDITIONS = [(0.0, 0.0, 100.0), (20.0, 0.7, 100.0), (25.0, 0.62, 60.0)]


def synthetic_cmapss(n_units, seed, truncate=False):
    """Run-to-failure engines that switch between operating conditions each cycle."""
    rng = np.random.RandomState(seed)
    rows, true_rul = [], []
    for u in range(1, n_units + 1):
        life = rng.randint(80, 160)
        stop = rng.randint(30, life - 5) if truncate else life
        for c in range(1, stop + 1):
            s1, s2, s3 = CONDITIONS[rng.randint(len(CONDITIONS))]
            offset = s1 * 2.0  # condition-dependent sensor level
            wear = c / life
            sensors = [500 + offset + 5 * wear + rng.normal(0, 0.3) for _ in range(21)]
            rows.append([u, c, s1 + rng.normal(0, 0.001), s2, s3] + sensors)
        true_rul.append(life - stop)
    return pd.DataFrame(rows, columns=COLUMN_NAMES), np.array(true_rul)


class TestConditionNormalizer(unittest.TestCase):

    def setUp(self):
        self.train, _ = synthetic_cmapss(12, seed=0)
        self.sensors = ["s_2", "s_3"]

    def test_condition_key(self):
        keys = condition_key(self.train)
        self.assertEqual(set(keys), {"0_100", "20_100", "25_60"})

    def test_normalisation_removes_condition_offsets(self):
        norm = ConditionNormalizer(self.sensors).fit(self.train)
        out = norm.transform(self.train)
        means = out.groupby("condition")[self.sensors].mean()
        self.assertTrue(np.allclose(means.to_numpy(), 0.0, atol=1e-8))
        self.assertEqual(set(out["condition"]), {0, 1, 2})

    def test_uses_training_statistics_only(self):
        norm = ConditionNormalizer(self.sensors).fit(self.train)
        before = {k: v.copy() for k, v in norm.stats.items()}
        test = self.train.copy()
        test[self.sensors] += 100.0
        norm.transform(test)
        for k in before:
            pd.testing.assert_frame_equal(before[k], norm.stats[k])

    def test_unseen_condition_maps_to_nearest(self):
        norm = ConditionNormalizer(self.sensors).fit(self.train)
        odd = self.train.head(3).copy()
        odd["setting_1"], odd["setting_3"] = 21.4, 99.0  # rounds to an unseen key
        out = norm.transform(odd)
        self.assertTrue((out["condition"] == norm.condition_ids["20_100"]).all())

    def test_transform_requires_fit(self):
        with self.assertRaises(RuntimeError):
            ConditionNormalizer(self.sensors).transform(self.train)


class TestMetrics(unittest.TestCase):

    def test_phm08_asymmetry(self):
        early = phm08_score(np.array([50.0]), np.array([40.0]))  # 10 cycles early
        late = phm08_score(np.array([50.0]), np.array([60.0]))   # 10 cycles late
        self.assertGreater(late, early)
        self.assertAlmostEqual(phm08_score(np.array([5.0]), np.array([5.0])), 0.0)

    def test_regression_metrics(self):
        m = regression_metrics(np.array([10.0, 20.0]), np.array([13.0, 16.0]))
        self.assertAlmostEqual(m["mae"], 3.5)
        self.assertAlmostEqual(m["rmse"], np.sqrt((9 + 16) / 2))
        self.assertAlmostEqual(m["late_predictions_pct"], 50.0)


class TestEndToEnd(unittest.TestCase):

    def test_official_protocol_on_synthetic_subset(self):
        train, _ = synthetic_cmapss(20, seed=1)
        test, true_rul = synthetic_cmapss(8, seed=2, truncate=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train.to_csv(tmp / "train_FD002.txt", sep=" ", header=False, index=False)
            test.to_csv(tmp / "test_FD002.txt", sep=" ", header=False, index=False)
            pd.Series(true_rul).to_csv(tmp / "RUL_FD002.txt", header=False, index=False)
            params = {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.2, "n_jobs": 1, "random_state": 0}
            rows, preds = evaluate_subset(tmp, "FD002", xgb_params=params)

        self.assertEqual([r["target"] for r in rows], ["uncapped", "capped_125"])
        self.assertEqual(len(preds), 8)
        self.assertEqual(preds["unit_id"].tolist(), list(range(1, 9)))
        np.testing.assert_array_equal(preds["true_rul"].to_numpy(), true_rul)
        self.assertTrue((preds[["pred_uncapped", "pred_capped_125"]] >= 0).all().all())
        for r in rows:
            self.assertEqual(r["test_engines"], 8)
            self.assertTrue(np.isfinite(r["rmse"]))


if __name__ == "__main__":
    unittest.main()
