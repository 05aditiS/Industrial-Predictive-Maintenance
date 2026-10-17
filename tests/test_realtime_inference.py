"""
Unit & Integration Tests for Real-Time Inference Engine (`tests.test_realtime_inference`)
----------------------------------------------------------------------------------------
Validates:
1. Model artifact and schema loading.
2. Schema adherence, dimensionality, and strict exclusion of unit_id & rul.
3. Stateful sequential telemetry ingestion and multi-engine isolation.
4. Engine reset and state diagnostics.
5. Causality and zero future-observation leakage.
6. Warm-up behavior policies.
7. Model inference determinism and anomaly score sign convention.
8. Machine health assessment boundaries and status thresholds.
9. Output structure, required fields, and non-reliance on ground truth RUL.
10. Batch-vs-real-time numerical parity across all 109 features and model scores.
11. Telemetry input validation (missing fields, duplicate cycles, non-numeric values).
"""

import sys
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.realtime_engine import (
    InferenceResult,
    RealTimeInferenceEngine,
    replay_engine_stream,
    validate_batch_vs_realtime_parity,
    REQUIRED_RAW_COLUMNS,
    SETTING_COLUMNS,
    SENSOR_COLUMNS
)


class TestRealTimeInferenceEngine(unittest.TestCase):
    """Comprehensive test suite for RealTimeInferenceEngine."""

    @classmethod
    def setUpClass(cls):
        cls.val_data_path = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"
        cls.engine = RealTimeInferenceEngine()

        # Load first 20 cycles of Unit 3 for fast synthetic testing
        df_val = pd.read_csv(cls.val_data_path)
        cls.u3_rows = (
            df_val[df_val["unit_id"] == 3]
            .sort_values("cycle")
            .reset_index(drop=True)
        )

    def setUp(self):
        self.engine.reset_all()

    # ----------------------------------------------------------------------
    # 1. Model Loading & Schema Verification
    # ----------------------------------------------------------------------

    def test_artifacts_loaded_correctly(self):
        """Verifies that models, schemas, and metadata are loaded upon initialization."""
        self.assertIsNotNone(self.engine.rul_model)
        self.assertIsNotNone(self.engine.anomaly_model)
        self.assertIsInstance(self.engine.feature_schema, list)
        self.assertEqual(len(self.engine.feature_schema), 109)
        self.assertIsInstance(self.engine.train_min_anomaly_score, float)
        self.assertIsInstance(self.engine.train_max_anomaly_score, float)
        self.assertGreater(self.engine.train_max_anomaly_score, self.engine.train_min_anomaly_score)

    def test_schema_excludes_unit_id_and_rul(self):
        """Verifies that unit_id and rul are strictly excluded from the 109-feature schema."""
        self.assertNotIn("unit_id", self.engine.feature_schema)
        self.assertNotIn("rul", self.engine.feature_schema)
        self.assertNotIn("actual_rul", self.engine.feature_schema)

    def test_schema_ordering_matches_persisted_json(self):
        """Verifies that engine feature ordering matches models/rul_feature_schema.json."""
        schema_path = PROJECT_ROOT / "models" / "rul_feature_schema.json"
        with open(schema_path, "r", encoding="utf-8") as f:
            expected = json.load(f)["features"]
        self.assertEqual(self.engine.feature_schema, expected)

    # ----------------------------------------------------------------------
    # 2. Stateful Telemetry Ingestion & Multi-Engine Isolation
    # ----------------------------------------------------------------------

    def test_single_engine_sequential_ingestion(self):
        """Verifies that an engine can ingest successive cycles and buffer caps at window_size."""
        for idx in range(15):
            row = self.u3_rows.iloc[idx]
            raw_pkt = {col: row[col] for col in REQUIRED_RAW_COLUMNS}
            res = self.engine.ingest_observation(raw_pkt)

            self.assertEqual(res.unit_id, 3)
            self.assertEqual(res.cycle, idx + 1)
            self.assertTrue(res.ready)
            self.assertEqual(res.status, "SCORED")

        state = self.engine.get_engine_state(3)
        self.assertIsNotNone(state)
        self.assertEqual(state["buffer_length"], 10)  # Capped at window_size=10
        self.assertEqual(state["last_cycle"], 15)
        self.assertEqual(state["total_cycles_ingested"], 15)

    def test_engine_reset(self):
        """Verifies that reset_engine clears telemetry buffer and state."""
        row = self.u3_rows.iloc[0]
        raw_pkt = {col: row[col] for col in REQUIRED_RAW_COLUMNS}
        self.engine.ingest_observation(raw_pkt)

        self.assertIn(3, self.engine.active_units)
        self.engine.reset_engine(3)
        self.assertNotIn(3, self.engine.active_units)
        self.assertIsNone(self.engine.get_engine_state(3))

    def test_multi_engine_isolation(self):
        """Verifies that observations from one engine do not affect another engine's state."""
        # Unit 3 cycle 1
        pkt_u3 = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        res_u3 = self.engine.ingest_observation(pkt_u3)

        # Unit 99 cycle 1 (distinct telemetry)
        pkt_u99 = pkt_u3.copy()
        pkt_u99["unit_id"] = 99
        pkt_u99["s_2"] = 700.0  # modified sensor
        res_u99 = self.engine.ingest_observation(pkt_u99)

        self.assertEqual(set(self.engine.active_units), {3, 99})
        self.assertNotEqual(res_u3.features["s_2"], res_u99.features["s_2"])

        # Resetting Unit 99 should not affect Unit 3
        self.engine.reset_engine(99)
        self.assertEqual(self.engine.active_units, [3])
        self.assertEqual(self.engine.get_engine_state(3)["last_cycle"], 1)

    # ----------------------------------------------------------------------
    # 3. Causality & Future-Leakage Prevention
    # ----------------------------------------------------------------------

    def test_strict_causality_and_no_future_leakage(self):
        """
        Validates causality: ensures that future observations (> t) cannot affect
        or alter the feature values or predictions computed at cycle t.
        """
        # Engine A: ingest cycles 1..10
        engine_a = RealTimeInferenceEngine()
        results_a = []
        for idx in range(10):
            pkt = {col: self.u3_rows.iloc[idx][col] for col in REQUIRED_RAW_COLUMNS}
            results_a.append(engine_a.ingest_observation(pkt))

        # Engine B: ingest cycles 1..10, then append future cycles 11..15 with extreme values
        engine_b = RealTimeInferenceEngine()
        results_b = []
        for idx in range(10):
            pkt = {col: self.u3_rows.iloc[idx][col] for col in REQUIRED_RAW_COLUMNS}
            results_b.append(engine_b.ingest_observation(pkt))

        # Now feed future spikes into Engine B
        for cycle_num in range(11, 16):
            future_pkt = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
            future_pkt["cycle"] = cycle_num
            future_pkt["s_2"] = 9999.0  # Extreme future reading
            future_pkt["s_9"] = 99999.0
            engine_b.ingest_observation(future_pkt)

        # Verify that all results 1..10 in Engine B match Engine A exactly
        for idx in range(10):
            self.assertEqual(results_a[idx].predicted_rul, results_b[idx].predicted_rul)
            self.assertEqual(results_a[idx].anomaly_score, results_b[idx].anomaly_score)
            self.assertEqual(results_a[idx].health_score, results_b[idx].health_score)
            self.assertEqual(results_a[idx].features, results_b[idx].features)

    # ----------------------------------------------------------------------
    # 4. Warm-Up Behavior
    # ----------------------------------------------------------------------

    def test_default_warmup_scores_from_cycle_1(self):
        """Verifies default min_warmup_cycles=1 scores immediately without NaNs."""
        pkt = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        res = self.engine.ingest_observation(pkt)

        self.assertTrue(res.ready)
        self.assertEqual(res.status, "SCORED")
        self.assertIsNotNone(res.predicted_rul)
        self.assertIsNotNone(res.anomaly_score)
        self.assertIsNotNone(res.health_score)

    def test_custom_warmup_policy(self):
        """Verifies that engine with min_warmup_cycles=5 returns WARMUP for cycles < 5."""
        engine_warmup = RealTimeInferenceEngine(min_warmup_cycles=5)

        for idx in range(4):
            pkt = {col: self.u3_rows.iloc[idx][col] for col in REQUIRED_RAW_COLUMNS}
            res = engine_warmup.ingest_observation(pkt)
            self.assertFalse(res.ready)
            self.assertEqual(res.status, "WARMUP")
            self.assertIn("Insufficient cycle history", res.reason)
            self.assertIsNone(res.predicted_rul)

        # 5th cycle should be ready and scored
        pkt_5 = {col: self.u3_rows.iloc[4][col] for col in REQUIRED_RAW_COLUMNS}
        res_5 = engine_warmup.ingest_observation(pkt_5)
        self.assertTrue(res_5.ready)
        self.assertEqual(res_5.status, "SCORED")
        self.assertIsNotNone(res_5.predicted_rul)

    # ----------------------------------------------------------------------
    # 5. Model Inference & Health Assessment Boundaries
    # ----------------------------------------------------------------------

    def test_anomaly_score_sign_convention(self):
        """Verifies that anomaly_score is inverted (-score_samples) so higher = more anomalous."""
        pkt = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        res = self.engine.ingest_observation(pkt)

        # score_samples from scikit-learn is typically negative (e.g. -0.52)
        # Therefore anomaly_score should be positive (~0.52)
        self.assertGreater(res.anomaly_score, 0.0)

    def test_health_metrics_boundedness(self):
        """Verifies that anomaly_risk in [0,1], rul_risk in [0,1], and health_score in [0,100]."""
        for idx in range(15):
            pkt = {col: self.u3_rows.iloc[idx][col] for col in REQUIRED_RAW_COLUMNS}
            res = self.engine.ingest_observation(pkt)

            self.assertGreaterEqual(res.anomaly_risk, 0.0)
            self.assertLessEqual(res.anomaly_risk, 1.0)

            self.assertGreaterEqual(res.rul_risk, 0.0)
            self.assertLessEqual(res.rul_risk, 1.0)

            self.assertGreaterEqual(res.health_score, 0.0)
            self.assertLessEqual(res.health_score, 100.0)

            self.assertIn(res.health_status, ["Healthy", "Warning", "Critical"])

    def test_health_status_threshold_logic(self):
        """Verifies exact status mapping from health score thresholds."""
        # Healthy >= 70
        pkt = {col: self.u3_rows.iloc[10][col] for col in REQUIRED_RAW_COLUMNS}
        res = self.engine.ingest_observation(pkt)
        if res.health_score >= 70.0:
            self.assertEqual(res.health_status, "Healthy")
        elif res.health_score >= 30.0:
            self.assertEqual(res.health_status, "Warning")
        else:
            self.assertEqual(res.health_status, "Critical")

    # ----------------------------------------------------------------------
    # 6. Operational Isolation from Ground Truth RUL
    # ----------------------------------------------------------------------

    def test_operational_inference_does_not_require_rul(self):
        """Verifies that omitting 'rul' entirely produces full valid predictions."""
        raw_no_rul = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        self.assertNotIn("rul", raw_no_rul)

        res = self.engine.ingest_observation(raw_no_rul)
        self.assertTrue(res.ready)
        self.assertIsNotNone(res.predicted_rul)

    def test_passing_rul_does_not_alter_predictions(self):
        """Verifies that passing a dummy or modified 'rul' key has zero impact on inference."""
        raw_pkt1 = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        raw_pkt2 = raw_pkt1.copy()
        raw_pkt2["rul"] = 999999.0  # Corrupted ground truth

        res1 = self.engine.ingest_observation(raw_pkt1)
        self.engine.reset_engine(3)
        res2 = self.engine.ingest_observation(raw_pkt2)

        self.assertEqual(res1.predicted_rul, res2.predicted_rul)
        self.assertEqual(res1.anomaly_score, res2.anomaly_score)
        self.assertEqual(res1.health_score, res2.health_score)

    # ----------------------------------------------------------------------
    # 7. Batch-vs-Real-Time Parity Validation
    # ----------------------------------------------------------------------

    def test_batch_vs_realtime_parity_unit_3(self):
        """
        Validates batch vs real-time parity over all 298 cycles of unseen validation Unit 3.
        Asserts max feature difference < 1e-4, exact prediction match, and 100% status agreement.
        """
        report = validate_batch_vs_realtime_parity(self.engine, val_data_path=self.val_data_path, unit_id=3)
        self.assertTrue(report["parity_passed"], f"Parity failed: {report}")
        self.assertLess(report["max_feature_difference"], 1e-4)
        self.assertLess(report["max_rul_difference"], 1e-4)
        self.assertLess(report["max_anomaly_score_difference"], 1e-4)
        self.assertLess(report["max_health_score_difference"], 1e-4)
        self.assertEqual(report["anomaly_flag_mismatches"], 0)
        self.assertEqual(report["health_status_mismatches"], 0)

    # ----------------------------------------------------------------------
    # 8. Reproducibility
    # ----------------------------------------------------------------------

    def test_stream_replay_reproducibility(self):
        """Verifies that replaying the same telemetry sequence twice yields identical outcomes."""
        df_run1 = replay_engine_stream(self.engine, val_data_path=self.val_data_path, unit_id=3, output_csv=None)
        df_run2 = replay_engine_stream(self.engine, val_data_path=self.val_data_path, unit_id=3, output_csv=None)

        np.testing.assert_array_equal(df_run1["predicted_rul"].values, df_run2["predicted_rul"].values)
        np.testing.assert_array_equal(df_run1["anomaly_score"].values, df_run2["anomaly_score"].values)
        np.testing.assert_array_equal(df_run1["health_score"].values, df_run2["health_score"].values)
        self.assertTrue((df_run1["health_status"] == df_run2["health_status"]).all())

    # ----------------------------------------------------------------------
    # 9. Input Validation
    # ----------------------------------------------------------------------

    def test_reject_missing_sensor_column(self):
        """Verifies that missing any required sensor column raises ValueError."""
        raw_bad = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        del raw_bad["s_7"]
        with self.assertRaises(ValueError) as ctx:
            self.engine.ingest_observation(raw_bad)
        self.assertIn("Missing required telemetry field: 's_7'", str(ctx.exception))

    def test_reject_missing_unit_id_or_cycle(self):
        """Verifies that missing unit_id or cycle raises ValueError."""
        raw_no_unit = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        del raw_no_unit["unit_id"]
        with self.assertRaises(ValueError):
            self.engine.ingest_observation(raw_no_unit)

        raw_no_cycle = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        del raw_no_cycle["cycle"]
        with self.assertRaises(ValueError):
            self.engine.ingest_observation(raw_no_cycle)

    def test_reject_duplicate_or_out_of_order_cycle(self):
        """Verifies that non-monotonic cycles (duplicate or backwards) raise ValueError."""
        pkt1 = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        pkt1["cycle"] = 5
        self.engine.ingest_observation(pkt1)

        # Duplicate cycle 5
        with self.assertRaises(ValueError) as ctx_dup:
            self.engine.ingest_observation(pkt1)
        self.assertIn("Out-of-order or duplicate cycle", str(ctx_dup.exception))

        # Backward cycle 4
        pkt_back = pkt1.copy()
        pkt_back["cycle"] = 4
        with self.assertRaises(ValueError) as ctx_back:
            self.engine.ingest_observation(pkt_back)
        self.assertIn("Out-of-order or duplicate cycle", str(ctx_back.exception))

    def test_reject_non_numeric_sensor_value(self):
        """Verifies that string or NaN/Inf values in sensor readings raise ValueError."""
        raw_bad_str = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        raw_bad_str["s_2"] = "CORRUPTED"
        with self.assertRaises(ValueError):
            self.engine.ingest_observation(raw_bad_str)

        raw_bad_nan = {col: self.u3_rows.iloc[0][col] for col in REQUIRED_RAW_COLUMNS}
        raw_bad_nan["s_9"] = float("nan")
        with self.assertRaises(ValueError):
            self.engine.ingest_observation(raw_bad_nan)

    def test_reject_unsupported_input_type(self):
        """Verifies that passing an invalid type raises TypeError."""
        with self.assertRaises(TypeError):
            self.engine.ingest_observation(["not", "a", "dict"])


if __name__ == "__main__":
    unittest.main()
