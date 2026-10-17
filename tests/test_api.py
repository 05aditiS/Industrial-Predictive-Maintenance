"""
Unit & Integration Test Suite for FastAPI REST Service (`tests.test_api`)
------------------------------------------------------------------------
Validates:
1. Application initialization, OpenAPI generation, and `/health` route.
2. Telemetry ingestion endpoint (`POST /api/v1/telemetry`).
3. Pydantic schema validation (missing fields, malformed types, ground truth 'rul' forbidden).
4. Stateful streaming engine diagnostics (`GET /api/v1/engines/{unit_id}/state`).
5. Engine state reset isolation (`DELETE /api/v1/engines/{unit_id}/state`).
6. Error handling (duplicate cycle -> 400, out-of-order cycle -> 400, unknown unit -> 404).
7. End-to-end API-vs-Engine numerical parity across sequential telemetry.
"""

import sys
import unittest
from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import app, create_app
from src.inference.realtime_engine import RealTimeInferenceEngine, REQUIRED_RAW_COLUMNS


class TestFastAPIService(unittest.TestCase):
    """Test suite for FastAPI predictive maintenance REST microservice."""

    @classmethod
    def setUpClass(cls):
        # Initialize test client using the FastAPI application lifespan
        cls._client_ctx = TestClient(app)
        cls.client = cls._client_ctx.__enter__()

        # Load first 15 cycles of validation Unit 3 for deterministic testing
        val_path = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"
        df_val = pd.read_csv(val_path)
        cls.u3_rows = (
            df_val[df_val["unit_id"] == 3]
            .sort_values("cycle")
            .reset_index(drop=True)
        )

    @classmethod
    def tearDownClass(cls):
        cls._client_ctx.__exit__(None, None, None)

    def setUp(self):
        # Reset engine state between test runs
        if hasattr(app.state, "engine_manager") and app.state.engine_manager:
            app.state.engine_manager.reset_all()

    # ----------------------------------------------------------------------
    # 1. Application & Health Endpoints
    # ----------------------------------------------------------------------

    def test_health_check_endpoint(self):
        """Verifies GET /health returns service status and engine readiness."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["inference_engine"], "ready")
        self.assertEqual(data["version"], "0.1.0")
        self.assertIsInstance(data["active_engines_count"], int)
        self.assertIsInstance(data["model_artifacts"], list)
        self.assertEqual(len(data["model_artifacts"]), 4)

    def test_openapi_schema_endpoint(self):
        """Verifies GET /openapi.json contains expected endpoints and schemas."""
        response = self.client.get("/openapi.json")
        self.assertEqual(response.status_code, 200)

        openapi = response.json()
        self.assertIn("paths", openapi)
        paths = openapi["paths"]
        self.assertIn("/health", paths)
        self.assertIn("/api/v1/telemetry", paths)
        self.assertIn("/api/v1/engines/{unit_id}/state", paths)

    # ----------------------------------------------------------------------
    # 2. Telemetry Ingestion Endpoint
    # ----------------------------------------------------------------------

    def test_valid_telemetry_ingestion(self):
        """Verifies POST /api/v1/telemetry successfully scores a valid observation."""
        row = self.u3_rows.iloc[0]
        payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                   for col in REQUIRED_RAW_COLUMNS}

        response = self.client.post("/api/v1/telemetry", json=payload)
        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["unit_id"], 3)
        self.assertEqual(data["cycle"], 1)
        self.assertTrue(data["ready"])
        self.assertEqual(data["status"], "SCORED")
        self.assertIsNone(data["reason"])

        # Metric types & boundaries
        self.assertIsInstance(data["predicted_rul"], float)
        self.assertIsInstance(data["anomaly_score"], float)
        self.assertIn(data["is_anomaly"], [0, 1])
        self.assertGreaterEqual(data["anomaly_risk"], 0.0)
        self.assertLessEqual(data["anomaly_risk"], 1.0)
        self.assertGreaterEqual(data["rul_risk"], 0.0)
        self.assertLessEqual(data["rul_risk"], 1.0)
        self.assertGreaterEqual(data["health_score"], 0.0)
        self.assertLessEqual(data["health_score"], 100.0)
        self.assertIn(data["health_status"], ["Healthy", "Warning", "Critical"])

    # ----------------------------------------------------------------------
    # 3. Input Validation & Leakage Prevention
    # ----------------------------------------------------------------------

    def test_reject_missing_required_sensor_field(self):
        """Verifies that omitting a required sensor returns 422 Unprocessable Entity."""
        row = self.u3_rows.iloc[0]
        payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                   for col in REQUIRED_RAW_COLUMNS}
        del payload["s_7"]  # Missing required sensor

        response = self.client.post("/api/v1/telemetry", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_reject_missing_unit_id_or_cycle(self):
        """Verifies that omitting unit_id or cycle returns 422."""
        row = self.u3_rows.iloc[0]
        payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                   for col in REQUIRED_RAW_COLUMNS}
        del payload["unit_id"]

        response = self.client.post("/api/v1/telemetry", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_reject_malformed_numeric_field(self):
        """Verifies that non-numeric sensor reading returns 422."""
        row = self.u3_rows.iloc[0]
        payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                   for col in REQUIRED_RAW_COLUMNS}
        payload["s_9"] = "NOT_A_FLOAT"

        response = self.client.post("/api/v1/telemetry", json=payload)
        self.assertEqual(response.status_code, 422)

    def test_reject_ground_truth_rul_field(self):
        """
        Verifies that passing ground-truth 'rul' is forbidden by schema extra='forbid'
        and rejected with HTTP 422, strictly preventing ground-truth leakage.
        """
        row = self.u3_rows.iloc[0]
        payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                   for col in REQUIRED_RAW_COLUMNS}
        payload["rul"] = 297.0  # Ground truth RUL injection

        response = self.client.post("/api/v1/telemetry", json=payload)
        self.assertEqual(response.status_code, 422)

    # ----------------------------------------------------------------------
    # 4. Stateful Streaming Diagnostics & Multi-Engine Isolation
    # ----------------------------------------------------------------------

    def test_state_endpoint_tracks_progression(self):
        """Verifies GET /api/v1/engines/{unit_id}/state updates with cycle progression."""
        # Query untracked engine -> 404
        resp_404 = self.client.get("/api/v1/engines/999/state")
        self.assertEqual(resp_404.status_code, 404)

        # Ingest 5 cycles for Unit 3
        for idx in range(5):
            row = self.u3_rows.iloc[idx]
            payload = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                       for col in REQUIRED_RAW_COLUMNS}
            self.client.post("/api/v1/telemetry", json=payload)

        # Query state for Unit 3 -> 200
        resp_state = self.client.get("/api/v1/engines/3/state")
        self.assertEqual(resp_state.status_code, 200)

        data = resp_state.json()
        self.assertEqual(data["unit_id"], 3)
        self.assertTrue(data["has_received_telemetry"])
        self.assertEqual(data["latest_cycle"], 5)
        self.assertEqual(data["buffer_length"], 5)
        self.assertTrue(data["ready_for_scoring"])
        self.assertEqual(data["total_cycles_ingested"], 5)

    def test_multi_engine_state_isolation(self):
        """Verifies Unit 1 state never leaks into Unit 2 state."""
        # Feed Unit 1 (2 cycles)
        p1 = {col: float(self.u3_rows.iloc[0][col]) if col not in ["unit_id", "cycle"] else int(self.u3_rows.iloc[0][col])
              for col in REQUIRED_RAW_COLUMNS}
        p1["unit_id"] = 1
        p1["cycle"] = 1
        self.client.post("/api/v1/telemetry", json=p1)

        p1["cycle"] = 2
        self.client.post("/api/v1/telemetry", json=p1)

        # Feed Unit 2 (1 cycle)
        p2 = p1.copy()
        p2["unit_id"] = 2
        p2["cycle"] = 1
        self.client.post("/api/v1/telemetry", json=p2)

        # Verify states remain separate
        s1 = self.client.get("/api/v1/engines/1/state").json()
        s2 = self.client.get("/api/v1/engines/2/state").json()

        self.assertEqual(s1["latest_cycle"], 2)
        self.assertEqual(s1["buffer_length"], 2)

        self.assertEqual(s2["latest_cycle"], 1)
        self.assertEqual(s2["buffer_length"], 1)

    # ----------------------------------------------------------------------
    # 5. Engine State Reset Endpoint
    # ----------------------------------------------------------------------

    def test_reset_engine_endpoint(self):
        """Verifies DELETE /api/v1/engines/{unit_id}/state clears unit without affecting others."""
        # Setup Unit 1 and Unit 2
        p1 = {col: float(self.u3_rows.iloc[0][col]) if col not in ["unit_id", "cycle"] else int(self.u3_rows.iloc[0][col])
              for col in REQUIRED_RAW_COLUMNS}
        p1["unit_id"] = 10
        self.client.post("/api/v1/telemetry", json=p1)

        p2 = p1.copy()
        p2["unit_id"] = 20
        self.client.post("/api/v1/telemetry", json=p2)

        # Reset Unit 10
        resp_del = self.client.delete("/api/v1/engines/10/state")
        self.assertEqual(resp_del.status_code, 200)
        self.assertEqual(resp_del.json()["status"], "reset_successful")

        # Unit 10 should now be 404
        self.assertEqual(self.client.get("/api/v1/engines/10/state").status_code, 404)

        # Unit 20 should remain untouched
        resp_u20 = self.client.get("/api/v1/engines/20/state")
        self.assertEqual(resp_u20.status_code, 200)
        self.assertEqual(resp_u20.json()["unit_id"], 20)

    # ----------------------------------------------------------------------
    # 6. Error Handling (400 Bad Request)
    # ----------------------------------------------------------------------

    def test_reject_duplicate_and_out_of_order_cycle(self):
        """Verifies duplicate and backwards cycles return HTTP 400 Bad Request."""
        p = {col: float(self.u3_rows.iloc[0][col]) if col not in ["unit_id", "cycle"] else int(self.u3_rows.iloc[0][col])
             for col in REQUIRED_RAW_COLUMNS}
        p["unit_id"] = 5
        p["cycle"] = 10
        resp1 = self.client.post("/api/v1/telemetry", json=p)
        self.assertEqual(resp1.status_code, 200)

        # Duplicate cycle 10
        resp_dup = self.client.post("/api/v1/telemetry", json=p)
        self.assertEqual(resp_dup.status_code, 400)
        self.assertIn("Out-of-order or duplicate cycle", resp_dup.json()["detail"])

        # Backward cycle 9
        p["cycle"] = 9
        resp_back = self.client.post("/api/v1/telemetry", json=p)
        self.assertEqual(resp_back.status_code, 400)
        self.assertIn("Out-of-order or duplicate cycle", resp_back.json()["detail"])

    # ----------------------------------------------------------------------
    # 7. End-to-End API-vs-Engine Parity Validation
    # ----------------------------------------------------------------------

    def test_api_vs_engine_exact_parity(self):
        """
        Validates that API responses are identical within floating-point tolerance
        to direct RealTimeInferenceEngine method calls across 10 sequential cycles.
        """
        direct_engine = RealTimeInferenceEngine()
        direct_engine.reset_engine(3)

        tolerance = 1e-4

        for idx in range(10):
            row = self.u3_rows.iloc[idx]
            raw_pkt = {col: float(row[col]) if col not in ["unit_id", "cycle"] else int(row[col])
                       for col in REQUIRED_RAW_COLUMNS}

            # Direct engine call
            direct_res = direct_engine.ingest_observation(raw_pkt)

            # API call
            api_resp = self.client.post("/api/v1/telemetry", json=raw_pkt)
            self.assertEqual(api_resp.status_code, 200)
            api_data = api_resp.json()

            # Numerical comparisons
            self.assertAlmostEqual(api_data["predicted_rul"], direct_res.predicted_rul, delta=tolerance)
            self.assertAlmostEqual(api_data["anomaly_score"], direct_res.anomaly_score, delta=tolerance)
            self.assertAlmostEqual(api_data["anomaly_risk"], direct_res.anomaly_risk, delta=tolerance)
            self.assertAlmostEqual(api_data["rul_risk"], direct_res.rul_risk, delta=tolerance)
            self.assertAlmostEqual(api_data["health_score"], direct_res.health_score, delta=tolerance)

            # Categorical & flag parity
            self.assertEqual(api_data["is_anomaly"], direct_res.is_anomaly)
            self.assertEqual(api_data["health_status"], direct_res.health_status)
            self.assertEqual(api_data["status"], direct_res.status)


if __name__ == "__main__":
    unittest.main()
