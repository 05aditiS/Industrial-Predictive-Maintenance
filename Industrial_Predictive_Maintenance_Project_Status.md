# Industrial Predictive Maintenance Platform - Project Status

## Overall Status: Stages 1–14 COMPLETE

Current Development Stage: **Stage 14 Complete (all roadmap stages delivered)**

---

## 🧭 Multi-Stage Roadmap Progress

- [x] **Stage 1: Engineering Architecture & Modular Skeleton** ✅ COMPLETE
- [x] **Stage 2: Sensor Telemetry Processing & RUL Target Engineering** ✅ COMPLETE
- [x] **Stage 3: Sensor Degradation & Visual Analysis** ✅ COMPLETE
- [x] **Stage 4: Causal Time-Series Feature Engineering** ✅ COMPLETE
- [x] **Stage 5: Leakage-Safe Engine-Level Train/Validation Splitting** ✅ COMPLETE
- [x] **Stage 6: Baseline RUL Modeling & Validation** ✅ COMPLETE
- [x] **Stage 7: Model Comparison: Random Forest vs XGBoost** ✅ COMPLETE
- [x] **Stage 8: RUL Target Capping Experiment & Low-RUL Error Analysis** ✅ COMPLETE
- [x] **Stage 9: SHAP Explainability & Feature Importance** ✅ COMPLETE
- [x] **Stage 10: Anomaly Detection & Machine Health Assessment** ✅ COMPLETE
- [x] **Stage 11: Simulated Real-Time Inference Engine** ✅ COMPLETE
- [x] **Stage 12: FastAPI REST Service** ✅ COMPLETE
- [x] **Stage 13: Maintenance Intelligence (RAG + LLM)** ✅ COMPLETE
- [x] **Stage 14: Interactive Plant Health Dashboard** ✅ COMPLETE

---

## 🤖 Primary Validated RUL Model Status

- **Model Binary**: `models/rul_xgboost.joblib`
- **Feature Schema**: `models/rul_feature_schema.json` (109 numeric features)
- **Validation Dataset**: `data/processed/CMAPSS/train_engineered_val.csv` (20 unseen engines, 4,217 rows)
- **Performance Metrics**:
  - **MAE (Mean Absolute Error)**: `11.7853` cycles
  - **RMSE (Root Mean Squared Error)**: `20.7778` cycles
  - **R² Score**: `0.9115` (91.15% variance explained)

---

## ⚡ Stage 11: Simulated Real-Time Inference Engine Summary

- **Module**: [`src/inference/realtime_engine.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/inference/realtime_engine.py)
- **Batch-vs-Real-Time Parity**: Validated over 298 cycles of Unit 3 (Max RUL diff: `0.000`, Max Anomaly diff: `0.000`, Max Health diff: `2.050e-06`, 0 mismatches).
- **Causality & Future-Leakage**: Strict isolation verified (future modifications do not affect prior inferences).
- **Stage 11 Artifacts**: [`docs/realtime_inference_demo.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/realtime_inference_demo.csv), [`docs/figures/realtime_inference_demo.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/realtime_inference_demo.png).

---

## 🚀 Stage 12: FastAPI REST Service Summary

### 1. Modular API Architecture
- **Application Entrypoint**: [`src/api/main.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/api/main.py)
- **Pydantic Validation Schemas**: [`src/api/schemas.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/api/schemas.py)
- **Versioned API Routes (`/api/v1`)**: [`src/api/routes.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/api/routes.py)
- **Thread-Safe State Manager**: [`src/api/state.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/api/state.py) (`EngineManager` with `threading.Lock`)
- **Package Exports**: [`src/api/__init__.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/api/__init__.py)

### 2. Endpoints Implemented

| Method | Route | Description | Status Codes |
| :--- | :--- | :--- | :--- |
| **GET** | `/health` | Service liveness & ML engine readiness verification | `200` |
| **POST** | `/api/v1/telemetry` | Ingests single cycle telemetry & returns RUL, anomaly, health metrics | `200`, `400`, `422`, `500` |
| **GET** | `/api/v1/engines/{unit_id}/state` | Retrieves telemetry buffer length, latest cycle, and readiness | `200`, `404` |
| **DELETE**| `/api/v1/engines/{unit_id}/state` | Resets streaming buffer for a specific engine unit | `200` |
| **GET** | `/docs` / `/redoc` | Interactive Swagger / OpenAPI documentation portals | `200` |

### 3. Operational Invariants & Security
- **No Ground-Truth Leakage**: Pydantic schema uses `extra="forbid"`, automatically rejecting any incoming telemetry packet containing ground truth `rul` with HTTP `422 Unprocessable Entity`.
- **Preloaded ML Artifacts**: `RealTimeInferenceEngine` is initialized once during application lifespan startup; artifacts are never reloaded per request.
- **Thread Safety**: Single-process concurrency safety is guaranteed via `EngineManager` synchronization locks.
- **Multi-Engine Isolation**: Verified that streaming state and resets for Unit A never modify Unit B.
- **API-vs-Engine Parity**: Validated exact bit-for-bit parity between API HTTP responses and direct inference engine method calls.

---

## 🧠 Stage 13: Maintenance Intelligence Summary

- **Package**: `src/rag/` (knowledge_base, retriever, sensor_context, generator, assistant)
- **Corpus**: `docs/knowledge_base/` (9 illustrative documents, 36 section chunks, cited as `[DOC-ID §Section]`)
- **Retrieval**: TF-IDF cosine similarity (offline, deterministic); health-status policy section always pinned first
- **Sensor context**: healthy baseline `models/sensor_baseline.json` built from training engines only (`python -m src.rag.sensor_context`); drift reported as z-scores with degradation-direction check
- **Generation**: extractive (default, offline) or Claude via `ANTHROPIC_API_KEY`, with extractive fallback
- **Endpoints**: `GET /api/v1/engines/{unit_id}/recommendation`, `POST /api/v1/maintenance/query`, `GET /api/v1/maintenance/documents`

---

## 📺 Stage 14: Operational Dashboard Summary

- **Page**: `src/dashboard/index.html`, served at `/dashboard` (single file, no build step, no CDN)
- **Replay simulator**: `src/api/simulator.py` replays raw C-MAPSS rows of the validation engines through `EngineManager.ingest`; stream length is never exposed
- **Endpoints**: `GET /api/v1/fleet`, `GET /api/v1/engines/{unit_id}/history`, `POST /api/v1/simulation/start|step`, `GET /api/v1/simulation/status`
- **Views**: fleet status tiles, fleet table, health / RUL / anomaly-risk small multiples with shared crosshair, data table, maintenance assistant panel
- **Screenshots**: `docs/figures/dashboard/`

---

## 🔧 Parity Fix (Stages 4 & 11)

Constant 10-cycle windows have undefined kurtosis, and pandas versions disagree (`rolling().kurt()` returns -3.0 in pandas ≥ 3 while `Series.kurt()` returns 0.0). Both the batch feature pipeline and the real-time engine now pin constant-window kurtosis to 0.0, restoring batch-vs-real-time parity on newer pandas. **Re-run Stage 4 onward (features → split → models) after pulling this change** so the trained models match the features served in real time.

---

## 🧪 Test Suite Verification

- **Total Suite Tests**: 77 original tests + 30 new Stage 13/14 tests (`tests/test_rag.py`, `tests/test_fleet_api.py`) (`python -m unittest discover -s tests -p "test_*.py"`)
  - Stage 5 Split Tests: **3 passed** ([`tests/test_split_dataset.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_split_dataset.py))
  - Stage 6 Baseline RF Tests: **6 passed** ([`tests/test_baseline_model.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_baseline_model.py))
  - Stage 7 XGBoost Tests: **7 passed** ([`tests/test_xgboost_model.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_xgboost_model.py))
  - Stage 8 RUL Capping Tests: **7 passed** ([`tests/test_rul_cap_experiment.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_rul_cap_experiment.py))
  - Stage 9 SHAP Explainability Tests: **6 passed** ([`tests/test_shap_explainability.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_shap_explainability.py))
  - Stage 10 Anomaly Tests: **15 passed** ([`tests/test_anomaly_detection.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_anomaly_detection.py))
  - Stage 11 Real-Time Tests: **21 passed** ([`tests/test_realtime_inference.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_realtime_inference.py))
  - **Stage 12 FastAPI REST Tests**: **12 passed** ([`tests/test_api.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_api.py))
