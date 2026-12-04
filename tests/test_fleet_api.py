"""
Integration Test Suite for Stage 13/14 API Endpoints (`tests.test_fleet_api`)
----------------------------------------------------------------------------
Requires the trained artifacts in models/ and the replay file
data/raw/CMAPSS/train_FD001.txt (same prerequisites as tests/test_api.py).

Validates:
1. Dashboard page and root redirect.
2. Telemetry replay: start/step/status, validation engines by default, no
   stream length (true RUL) exposed, unknown units rejected.
3. Fleet snapshot, per-engine history, and reset clearing history.
4. Replay results match direct engine inference (same ingest path).
5. Maintenance endpoints: recommendation, free-text query, 404s, documents.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.api.main import app
from src.api.simulator import FleetReplaySimulator, SimulatorUnavailable
from src.data.make_dataset import load_raw_cmapss_data
from src.inference.realtime_engine import REQUIRED_RAW_COLUMNS, RealTimeInferenceEngine

RAW_PATH = PROJECT_ROOT / "data" / "raw" / "CMAPSS" / "train_FD001.txt"
VAL_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"


class TestFleetAndMaintenanceAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()
        cls.val_units = sorted(pd.read_csv(VAL_PATH, usecols=["unit_id"])["unit_id"].unique().tolist())

    @classmethod
    def tearDownClass(cls):
        cls._ctx.__exit__(None, None, None)

    def setUp(self):
        app.state.engine_manager.reset_all()
        app.state.simulator = None

    # 1 ---------------------------------------------------------------
    def test_dashboard_served_and_root_redirects(self):
        r = self.client.get("/dashboard")
        self.assertEqual(r.status_code, 200)
        self.assertIn("text/html", r.headers["content-type"])
        self.assertIn("Machine Health", r.text)
        r = self.client.get("/", follow_redirects=False)
        self.assertIn(r.status_code, (302, 307))
        self.assertEqual(r.headers["location"], "/dashboard")

    # 2 ---------------------------------------------------------------
    def test_replay_defaults_to_validation_engines(self):
        r = self.client.post("/api/v1/simulation/start", json={"num_units": 3})
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual([e["unit_id"] for e in body["engines"]], self.val_units[:3])
        self.assertIn("validation", body["source"])
        for e in body["engines"]:
            self.assertEqual(set(e), {"unit_id", "cycles_replayed", "finished"})

    def test_step_before_start_conflicts(self):
        r = self.client.post("/api/v1/simulation/step", json={"cycles": 1})
        self.assertEqual(r.status_code, 409)

    def test_unknown_unit_rejected(self):
        r = self.client.post("/api/v1/simulation/start", json={"unit_ids": [9999]})
        self.assertEqual(r.status_code, 400)

    def test_step_validation(self):
        self.client.post("/api/v1/simulation/start", json={"num_units": 1})
        self.assertEqual(self.client.post("/api/v1/simulation/step", json={"cycles": 0}).status_code, 422)
        self.assertEqual(self.client.post("/api/v1/simulation/step", json={"cycles": 1, "rul": 5}).status_code, 422)

    def test_missing_dataset_raises_unavailable(self):
        sim = FleetReplaySimulator(app.state.engine_manager, dataset_path=PROJECT_ROOT / "nope.txt")
        with self.assertRaises(SimulatorUnavailable):
            sim.start(num_units=1)

    # 3 + 4 -----------------------------------------------------------
    def test_replay_fleet_history_and_parity(self):
        unit = self.val_units[0]
        self.client.post("/api/v1/simulation/start", json={"unit_ids": [unit]})
        r = self.client.post("/api/v1/simulation/step", json={"cycles": 25})
        self.assertEqual(r.json()["ingested"], 25)

        fleet = self.client.get("/api/v1/fleet").json()
        self.assertEqual(len(fleet["engines"]), 1)
        self.assertEqual(fleet["engines"][0]["cycle"], 25)
        self.assertEqual(fleet["engines"][0]["cycles_ingested"], 25)
        self.assertEqual(sum(fleet["status_counts"].values()), 1)

        hist = self.client.get(f"/api/v1/engines/{unit}/history").json()
        self.assertEqual([h["cycle"] for h in hist["history"]], list(range(1, 26)))
        self.assertIn("s_11", hist["latest_sensors"])
        self.assertEqual(len(self.client.get(f"/api/v1/engines/{unit}/history?last_n=5").json()["history"]), 5)

        # Same results as feeding the raw rows to a fresh engine directly.
        engine = RealTimeInferenceEngine(
            PROJECT_ROOT / "models" / "rul_xgboost.joblib",
            PROJECT_ROOT / "models" / "rul_feature_schema.json",
            PROJECT_ROOT / "models" / "anomaly_isolation_forest.joblib",
            PROJECT_ROOT / "models" / "anomaly_scaler_metadata.json",
        )
        raw = load_raw_cmapss_data(RAW_PATH)
        rows = raw[raw["unit_id"] == unit].sort_values("cycle").head(25)[REQUIRED_RAW_COLUMNS]
        for (_, row), api_res in zip(rows.iterrows(), hist["history"]):
            direct = engine.ingest_observation(row.to_dict())
            self.assertAlmostEqual(direct.predicted_rul, api_res["predicted_rul"], places=4)
            self.assertAlmostEqual(direct.health_score, api_res["health_score"], places=4)

        # Reset clears history and removes the engine from the fleet.
        self.client.delete(f"/api/v1/engines/{unit}/state")
        self.assertEqual(self.client.get(f"/api/v1/engines/{unit}/history").status_code, 404)
        self.assertEqual(self.client.get("/api/v1/fleet").json()["engines"], [])

    def test_replay_finishes(self):
        unit = self.val_units[0]
        self.client.post("/api/v1/simulation/start", json={"unit_ids": [unit]})
        n_rows = int((load_raw_cmapss_data(RAW_PATH)["unit_id"] == unit).sum())
        for _ in range(n_rows // 100 + 2):
            body = self.client.post("/api/v1/simulation/step", json={"cycles": 100}).json()
        self.assertFalse(body["running"])
        self.assertTrue(body["engines"][0]["finished"])
        self.assertEqual(body["engines"][0]["cycles_replayed"], n_rows)

    # 5 ---------------------------------------------------------------
    def test_recommendation_and_query(self):
        unit = self.val_units[0]
        self.assertEqual(self.client.get(f"/api/v1/engines/{unit}/recommendation").status_code, 404)
        self.client.post("/api/v1/simulation/start", json={"unit_ids": [unit]})
        self.client.post("/api/v1/simulation/step", json={"cycles": 30})

        rec = self.client.get(f"/api/v1/engines/{unit}/recommendation").json()
        self.assertEqual(rec["unit_id"], unit)
        self.assertEqual(rec["cycle"], 30)
        self.assertTrue(rec["citations"])
        self.assertEqual(rec["citations"][0]["doc_id"], "POL-HEALTH-001")
        self.assertTrue(rec["citations"][0]["section"].startswith(rec["health_status"]))

        q = self.client.post(
            "/api/v1/maintenance/query",
            json={"question": "How do I perform a borescope inspection?", "unit_id": unit},
        ).json()
        self.assertEqual(q["citations"][0]["doc_id"], "SOP-BORE-001")

        r = self.client.post("/api/v1/maintenance/query", json={"question": "hi?", "unit_id": 9999})
        self.assertEqual(r.status_code, 404)
        r = self.client.post("/api/v1/maintenance/query", json={"question": "x"})
        self.assertEqual(r.status_code, 422)

    def test_documents_listing(self):
        docs = self.client.get("/api/v1/maintenance/documents").json()
        ids = {d["doc_id"] for d in docs}
        self.assertIn("SOP-HPC-001", ids)
        self.assertIn("POL-HEALTH-001", ids)


if __name__ == "__main__":
    unittest.main()
