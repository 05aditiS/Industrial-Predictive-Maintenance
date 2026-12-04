# 🛠️ Industrial Predictive Maintenance & Maintenance Intelligence Platform

Predictive maintenance for turbofan engines using NASA C-MAPSS FD001 data.<br>
Combines RUL prediction, anomaly detection, health scoring, real-time inference, maintenance guidance, and an operational dashboard.

[![Python](https://img.shields.io/badge/Python-3-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-model-orange)](https://xgboost.readthedocs.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-service-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![SHAP](https://img.shields.io/badge/SHAP-explainability-4B8BBE)](https://shap.readthedocs.io/)

![Dashboard preview](docs/figures/dashboard/dashboard_light.png)

## ✨ Highlights

- XGBoost RUL model: **MAE 11.83**, **RMSE 21.03**, and **R² 0.909** on the held-out engine split.
- Evaluation uses **80 training engines**, **20 validation engines**, and **4,217 validation rows**.
- The model comparison evaluates **109 numeric features** and marks XGBoost as the winner over the Random Forest baseline.
- Isolation Forest flagged **229 of 4,217 observations (5.4%)**; the mean composite health score was **70.9/100**.
- The engine health summary reports **20 of 20 validation engines** as Critical at their final recorded cycles.
- SHAP sensor importance ranks **s_9 (core speed)** first, with an aggregate mean absolute SHAP value of **18.04 cycles**.
- The real-time demo contains **298 scored cycles**; comparison with the batch results shows a maximum RUL difference of **19.52 cycles** and one health-status mismatch.

## 📸 Demo

| <div align="center">Light mode</div> | <div align="center">Dark mode</div> |
|:---:|:---:|
| ![Dashboard in light mode](docs/figures/dashboard/dashboard_light.png) | ![Dashboard in dark mode](docs/figures/dashboard/dashboard_dark.png) |

On the dashboard, you can:

- Start a telemetry replay and control it with single-cycle, multi-cycle, and play controls.
- Review fleet health and select an engine to inspect its RUL, anomaly risk, health trend, and recent observations.
- Ask the maintenance assistant a question and view its cited guidance and sensor deviations.

## 🏗️ System Architecture

The platform has two parts: an **offline training pipeline** that builds the models, and an **online serving layer** that scores live telemetry and turns it into maintenance guidance.

### Overview

```mermaid
flowchart TB
    subgraph OFFLINE["Offline training pipeline"]
        A["Raw telemetry<br/>NASA C-MAPSS FD001"] --> B["Ingestion and RUL labels<br/>src/data"]
        B --> C["Causal feature engineering<br/>109 features, 10-cycle window<br/>src/features"]
        C --> D["Engine-level split<br/>80 train / 20 validation engines"]
        D --> E["XGBoost RUL model<br/>src/models"]
        D --> F["Isolation Forest anomaly model<br/>src/models"]
        D --> G["Healthy sensor baseline<br/>src/rag/sensor_context.py"]
        E --> H["RUL serving artifacts<br/>models/rul_xgboost.joblib<br/>models/rul_feature_schema.json"]
        F --> I["Anomaly serving artifacts<br/>models/anomaly_isolation_forest.joblib<br/>models/anomaly_scaler_metadata.json"]
        G --> J["Healthy sensor baseline<br/>models/sensor_baseline.json"]
    end

    subgraph ONLINE["Online serving layer"]
        K["Telemetry source<br/>live sensors or replay simulator"] --> L["FastAPI service<br/>src/api"]
        L --> M["Real-time inference engine<br/>src/inference"]
        H --> M
        I --> M
        M --> N["Composite health score<br/>Healthy / Warning / Critical"]
        N --> O["Maintenance assistant<br/>src/rag"]
        J --> O
        P["Knowledge base<br/>docs/knowledge_base"] --> O
        N --> Q["Operational dashboard<br/>/dashboard"]
        O --> Q
    end
```

The `models/` directory also contains `rul_baseline_random_forest.joblib`, `rul_xgboost_uncapped.joblib`, and `rul_xgboost_capped125.joblib` experiment artifacts.

### Real-time scoring of one cycle

```mermaid
flowchart LR
    P["Telemetry packet<br/>unit_id, cycle,<br/>3 settings, 21 sensors"] --> Q["Validation<br/>rejects rul field,<br/>duplicate or old cycles"]
    Q --> R["Per-engine buffer<br/>last 10 cycles"]
    R --> S["109-feature vector"]
    S --> T["XGBoost<br/>predicted RUL"]
    S --> U["Isolation Forest<br/>anomaly score"]
    T --> V["RUL risk<br/>125-cycle reference"]
    U --> W["Anomaly risk<br/>train-derived bounds"]
    V --> X["Health score<br/>0.5 x anomaly risk plus 0.5 x RUL risk"]
    W --> X
    X --> Y["Status<br/>Healthy / Warning / Critical"]
```

### Maintenance assistant flow

```mermaid
sequenceDiagram
    participant D as Dashboard
    participant API as FastAPI
    participant E as InferenceEngine
    participant R as RAGAssistant
    participant KB as KnowledgeBase

    D->>API: "GET /api/v1/engines/{unit_id}/recommendation"
    API->>E: "get latest scored cycle for unit_id"
    E-->>API: "health status, predicted RUL, features"
    API->>R: "recommend result"
    R->>R: "find sensors drifting from healthy baseline"
    R->>KB: "search procedures using TF-IDF"
    KB-->>R: "matching sections"
    R-->>API: "guidance with citations"
    API-->>D: "answer, cited sections, and drifting sensors"
```

The recommendation endpoint is `GET /api/v1/engines/{unit_id}/recommendation`.

### Components

| Layer | Module | Role |
| :-- | :-- | :-- |
| Data | `src/data` | Load C-MAPSS files, compute RUL labels, engine-level split |
| Features | `src/features` | Rolling mean, std, RMS, kurtosis, difference, and slope over the last 10 cycles |
| Models | `src/models` | Random Forest baseline, XGBoost RUL model, capping experiment, SHAP, Isolation Forest |
| Inference | `src/inference` | Stateful cycle-by-cycle scoring with causal features |
| API | `src/api` | REST endpoints, request validation, engine state, replay simulator |
| Assistant | `src/rag` | Sensor-drift detection, document retrieval, cited answers |
| Dashboard | `src/dashboard` | Fleet view, engine trends, assistant panel |

**Design principles**

- **No data leakage**: features use only current and past cycles; API requests cannot provide true RUL.
- **Train once, serve many**: serving models are loaded at application startup and reused for requests.
- **Shared ingestion path**: replay uses the same `EngineManager.ingest` path as live telemetry.
- **Grounded guidance**: recommendations cite the knowledge-base sections used.

## 🧰 Tech Stack

| Area | Tools |
|---|---|
| Data and features | Python, pandas, NumPy |
| RUL and anomaly models | XGBoost, scikit-learn, Isolation Forest |
| Model explanations | SHAP |
| API | FastAPI, Pydantic, Uvicorn |
| Maintenance assistant | scikit-learn TF-IDF retrieval, extractive answers, optional Anthropic Claude |
| Dashboard | HTML, CSS, JavaScript |
| Figures | Matplotlib |
| Tests | Python `unittest` |

## 🚀 Quick Start

### Clone and install

```powershell
git clone https://github.com/05aditiS/Industrial-Predictive-Maintenance.git
cd Industrial-Predictive-Maintenance
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### Add the dataset

Place the NASA C-MAPSS `train_FD001.txt` file at `data/raw/CMAPSS/train_FD001.txt`.

### Prepare data and train

The dataset-labeling and feature-engineering functions do not provide module command-line entry points, so call those functions directly:

```powershell
python -c "from src.data.make_dataset import process_and_save_rul_dataset as p; p('data/raw/CMAPSS/train_FD001.txt','data/processed/CMAPSS/train_FD001_with_rul.csv')"
python -c "from src.features.engineering import create_engineered_dataset as c; c('data/processed/CMAPSS/train_FD001_with_rul.csv','data/processed/CMAPSS/train_FD001_engineered.csv')"
python -m src.data.split_dataset
python -m src.models.xgboost_model
python -m src.models.anomaly_detection
python -m src.rag.sensor_context
python -m src.models.subset_benchmark
```

### Run the service

```powershell
uvicorn src.api.main:app --port 8000
```

- Dashboard: <http://localhost:8000/dashboard>
- Interactive API docs: <http://localhost:8000/docs>
- ReDoc: <http://localhost:8000/redoc>

Run the test suite:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

The maintenance assistant works in offline extractive mode by default. Anthropic Claude answers are optional and require the `anthropic` package and an `ANTHROPIC_API_KEY`.

## 🐳 Run with Docker

Put `train_FD001.txt` in `data/raw/CMAPSS/` first.

```bash
docker compose build
docker compose run --rm train
docker compose up -d api
curl http://localhost:8000/health
docker compose down
```

## 📊 Dataset

This project uses NASA C-MAPSS FD001 turbofan sensor sequences to estimate remaining useful life. The validation split is engine-level: validation engines are held out from training.

| Split | Engines |
|---|---:|
| Training | 80 |
| Validation | 20 |
| Total | 100 |

The model-comparison results cover 4,217 validation rows.

## ⚙️ How It Works

### Causal features

Feature engineering uses the active sensor columns `s_2`, `s_3`, `s_4`, `s_7`, `s_8`, `s_9`, `s_11`, `s_12`, `s_13`, `s_14`, `s_15`, `s_17`, `s_20`, and `s_21`. For each, it creates a trailing 10-cycle mean, standard deviation, RMS, kurtosis, one-cycle difference, and 10-cycle trend slope. The model input also includes the raw sensor columns, the three operating settings, and cycle; the model-comparison file reports 109 numeric features. Transformations are computed per engine using current and past observations.

Sensor names used in this project:

| Sensor | Name |
|---|---|
| `s_2` | T24 LPC outlet temp |
| `s_3` | T30 HPC outlet temp |
| `s_4` | T50 LPT outlet temp |
| `s_7` | P30 HPC outlet pressure |
| `s_9` | Core speed |
| `s_11` | Ps30 static pressure |
| `s_12` | Fuel-flow ratio (phi), not a temperature |
| `s_15` | Bypass ratio |
| `s_20` | HPT coolant bleed |
| `s_21` | LPT coolant bleed |

### RUL model

The XGBoost regressor estimates remaining useful life in cycles. Model comparison and target-capping results are shown in [Results](#-results).

### Composite health score

The inference engine combines normalized anomaly risk with RUL risk:

```text
rul_risk = clip(1 - predicted_rul / 125, 0, 1)
health_score = clip(100 * (1 - (0.5 * anomaly_risk + 0.5 * rul_risk)), 0, 100)
```

| Status | Health score |
|---|---:|
| 🟢 Healthy | ≥ 70 |
| 🟡 Warning | ≥ 30 and < 70 |
| 🔴 Critical | < 30 |

### Maintenance assistant

The assistant retrieves relevant knowledge-base sections with TF-IDF, can add the engine's latest health and sensor-deviation context, and returns cited guidance. It uses extractive answers offline; an optional Claude-backed generator is available when configured.

The knowledge-base documents are illustrative examples for this project, not real manufacturer manuals.

## 📈 Results

### RUL model comparison

| Model | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² ↑ |
|---|---:|---:|---:|
| Random Forest Baseline | 12.18 | 21.14 | 0.908 |
| **XGBoost Regressor** | **11.83** | **21.03** | **0.909** |

![RUL model comparison](docs/figures/model_comparison.png)

<details>
<summary>More RUL plots</summary>

| Actual vs. predicted | Error distribution | Error vs. actual RUL |
|:---:|:---:|:---:|
| ![Actual versus predicted RUL](docs/figures/actual_vs_predicted_rul.png) | ![Prediction error distribution](docs/figures/prediction_error_distribution.png) | ![Prediction error versus actual RUL](docs/figures/prediction_error_vs_actual_rul.png) |

</details>

### Target capping

| Training target | Cap | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² ↑ |
|---|---:|---:|---:|---:|
| Uncapped | None | 11.83 | 21.03 | 0.909 |
| Capped | 125 | 25.20 | 44.75 | 0.590 |

<details>
<summary>Target-capping plots</summary>

| MAE by RUL range | Actual vs. predicted |
|:---:|:---:|
| ![MAE by RUL range](docs/figures/rul_cap/mae_by_rul_range.png) | ![Capping experiment actual versus predicted](docs/figures/rul_cap/actual_vs_predicted_comparison.png) |

| Error distribution | Error vs. actual RUL |
|:---:|:---:|
| ![Capping experiment error distribution](docs/figures/rul_cap/error_distribution_comparison.png) | ![Capping experiment error versus actual RUL](docs/figures/rul_cap/error_vs_actual_rul_comparison.png) |

![Engine prediction curves](docs/figures/rul_cap/engine_prediction_curves.png)

</details>

### SHAP

Top sensors are ranked by aggregate mean absolute SHAP value across their engineered features.

| Rank | Sensor | Name | Aggregate mean \|SHAP\| (cycles) |
|---:|---|---|---:|
| 1 | `s_9` | Core speed | 18.04 |
| 2 | `s_12` | Fuel-flow ratio (phi) | 16.44 |
| 3 | `s_2` | T24 LPC outlet temp | 9.21 |
| 4 | `s_15` | Bypass ratio | 7.29 |
| 5 | `s_20` | HPT coolant bleed | 6.60 |

<details>
<summary>SHAP feature results and plots</summary>

Top features from the feature-importance CSV:

| Rank | Feature | Mean absolute SHAP |
|---:|---|---:|
| 1 | `cycle` | 14.22 |
| 2 | `s_12_mean_10` | 11.18 |
| 3 | `s_9_rms_10` | 9.72 |
| 4 | `s_9_mean_10` | 7.83 |
| 5 | `s_2_mean_10` | 4.99 |

| SHAP summary | Top features | Sensor importance |
|:---:|:---:|:---:|
| ![SHAP summary beeswarm](docs/figures/shap/shap_summary_beeswarm.png) | ![Top feature importance](docs/figures/shap/top10_feature_importance.png) | ![Sensor importance](docs/figures/shap/sensor_importance.png) |

Local example predictions from the local-examples CSV:

| Example | Unit | Cycle | Actual RUL | Predicted RUL | Absolute error |
|---|---:|---:|---:|---:|---:|
| High RUL | 3 | 1 | 297 | 180.6 | 116.4 |
| Medium RUL | 3 | 193 | 105 | 96.7 | 8.3 |
| Low RUL | 3 | 298 | 0 | 4.0 | 4.0 |
| Largest error | 43 | 3 | 126 | 246.8 | 120.8 |

| High RUL | Medium RUL |
|:---:|:---:|
| ![Local SHAP explanation for high RUL](docs/figures/shap/local/high_rul.png) | ![Local SHAP explanation for medium RUL](docs/figures/shap/local/medium_rul.png) |
| Low RUL | Largest error |
| ![Local SHAP explanation for low RUL](docs/figures/shap/local/low_rul.png) | ![Local SHAP explanation for largest error](docs/figures/shap/local/large_error.png) |

</details>

SHAP explains the model's output, not the physical cause of degradation.

### Health assessment

| Status | Validation observations | Share |
|---|---:|---:|
| 🟢 Healthy | 2,575 | 61.1% |
| 🟡 Warning | 1,377 | 32.7% |
| 🔴 Critical | 265 | 6.3% |

The anomaly-results CSV contains 229 anomaly flags among 4,217 observations and a mean health score of 70.9/100. The engine summary reports all 20 validation engines as Critical at their final cycles; final predicted RUL ranges from 1.50 to 4.27 cycles.

<details>
<summary>Anomaly and health plots</summary>

| Anomaly score distribution | Score vs. actual RUL |
|:---:|:---:|
| ![Anomaly score distribution](docs/figures/anomaly/anomaly_score_distribution.png) | ![Anomaly score versus actual RUL](docs/figures/anomaly/anomaly_score_vs_actual_rul.png) |

| Anomaly score over cycles | Health score over cycles |
|:---:|:---:|
| ![Anomaly scores over cycles](docs/figures/anomaly/anomaly_scores_over_cycle.png) | ![Health score over cycles](docs/figures/anomaly/health_score_over_cycle.png) |

![Health status distribution](docs/figures/anomaly/health_status_distribution.png)

</details>

### Real-time engine

The real-time demo CSV contains 298 scored cycles for Unit 3. Comparing rows with matching unit and cycle in the batch anomaly-results CSV, anomaly scores, anomaly flags, and anomaly risk match; predicted RUL differs on every row, with a maximum absolute difference of 19.52 cycles. The maximum health-score difference is 0.56, and one health status differs.

![Real-time inference demo](docs/figures/realtime_inference_demo.png)

### Prediction intervals

Mondrian conformalized quantile regression uses 64 fit engines and 16 calibration engines, with calibration performed per predicted-RUL band. It was evaluated on the 20 validation engines against a target coverage of 90%.

| Predicted-RUL band | Validation rows | Coverage | Mean interval width (cycles) |
|---|---:|---:|---:|
| All | 4,217 | 80.9% | 44.1 |
| RUL ≤ 30 | 620 | 94.5% | 7.8 |
| RUL 31–60 | 600 | 80.2% | 9.6 |
| RUL 61–125 | 1,300 | 80.1% | 29.1 |
| RUL > 125 | 1,697 | 76.8% | 80.9 |

Overall coverage is below the 90% target. The RUL ≤ 30 band exceeds 90%; the RUL 31–60, RUL 61–125, and RUL > 125 bands are below 90%.

| Example prediction intervals | Coverage by RUL band |
|:---:|:---:|
| ![RUL interval examples](docs/figures/intervals/rul_interval_examples.png) | ![RUL interval coverage](docs/figures/intervals/rul_interval_coverage.png) |

### Benchmark on all C-MAPSS subsets (official test sets)

For each subset, the models are trained on all training engines, predict RUL at the last available cycle of each test engine, and are evaluated against the corresponding `RUL_FD00x.txt`. FD002 and FD004 use per-operating-condition sensor normalization fitted on training data and then applied to test data.

| Subset | Conditions | Fault modes | Test engines | Uncapped RMSE | Uncapped MAE | Capped RMSE | Capped MAE | Capped PHM08 score |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| FD001 | 1 | HPC | 100 | 26.50 | 19.71 | 17.90 | 13.06 | 583.85 |
| FD002 | 6 | HPC | 259 | 27.08 | 19.32 | 26.80 | 18.42 | 8,141.47 |
| FD003 | 1 | HPC + fan | 100 | 39.28 | 25.79 | 19.11 | 14.49 | 1,154.55 |
| FD004 | 6 | HPC + fan | 248 | 38.41 | 28.35 | 29.13 | 21.84 | 6,348.50 |

| RMSE across subsets | Last-cycle predictions |
|:---:|:---:|
| ![RUL RMSE by subset and target](docs/figures/subsets/subset_rmse.png) | ![Predicted versus true RUL at each test engine's last cycle](docs/figures/subsets/subset_predictions.png) |

Findings:

- Target capping lowers RMSE and MAE on every official test set; these test engines are truncated before failure, so capping helps with the remaining-life range represented at the last observed cycle.
- Multi-condition subsets have higher capped-target RMSE than their single-condition counterparts: FD002 vs. FD001 is 26.80 vs. 17.90, and FD004 vs. FD003 is 29.13 vs. 19.11.
- Condition normalization gives modest RMSE reductions. FD002 changes from 27.90 to 27.08 uncapped and 27.67 to 26.80 capped; FD004 changes from 40.51 to 38.41 uncapped and 29.52 to 29.13 capped.

## 🔌 API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/health` | Service and inference readiness |
| POST | `/api/v1/telemetry` | Score one sensor cycle and return predicted RUL with optional `rul_lower` and `rul_upper` bounds |
| GET | `/api/v1/engines/{unit_id}/state` | Inspect an engine's stream state |
| DELETE | `/api/v1/engines/{unit_id}/state` | Reset an engine's stream state |
| GET | `/api/v1/fleet` | Get the current fleet health snapshot |
| GET | `/api/v1/engines/{unit_id}/history` | Read an engine's inference history |
| POST | `/api/v1/simulation/start` | Start a telemetry replay |
| POST | `/api/v1/simulation/step` | Advance a telemetry replay |
| GET | `/api/v1/simulation/status` | Read replay status |
| POST | `/api/v1/maintenance/query` | Ask the maintenance assistant |
| GET | `/api/v1/engines/{unit_id}/recommendation` | Get cited engine guidance |
| GET | `/api/v1/maintenance/documents` | List knowledge-base documents |

The dashboard is at `/dashboard`; FastAPI's interactive docs are at `/docs`.

Example request using a sensor row from `train_FD001.txt`:

```bash
curl -X POST http://localhost:8000/api/v1/telemetry \
  -H "Content-Type: application/json" \
  -d '{"unit_id":1,"cycle":1,"setting_1":-0.0018,"setting_2":-0.0003,"setting_3":100.0000,"s_1":518.6747,"s_2":642.0938,"s_3":1588.6002,"s_4":1400.4143,"s_5":14.6099,"s_6":21.6075,"s_7":554.4777,"s_8":2388.0228,"s_9":9046.3501,"s_10":1.2998,"s_11":47.4718,"s_12":521.5744,"s_13":2388.0040,"s_14":8138.5028,"s_15":8.4217,"s_16":0.0296,"s_17":392.0713,"s_18":2388.0000,"s_19":100.0000,"s_20":39.0572,"s_21":23.4757}'
```

The telemetry request does not accept a ground-truth `rul` value.

## 📁 Project Structure

```text
.
├── Dockerfile
├── docker-compose.yml
├── configs/                 # Configuration files
├── data/
│   ├── raw/CMAPSS/          # Place train_FD001.txt here
│   └── processed/CMAPSS/    # Generated datasets
├── docs/
│   ├── figures/             # Model, SHAP, health, and dashboard figures
│   ├── knowledge_base/      # Illustrative maintenance guidance
│   └── *.csv                # Model and inference result tables
├── models/                  # Trained artifacts and sensor baseline
├── notebooks/               # Exploratory notebooks
├── src/
│   ├── api/                 # FastAPI application and routes
│   ├── dashboard/           # Dashboard page
│   ├── data/                # Dataset preparation and splitting
│   ├── features/            # Causal feature engineering
│   ├── inference/           # Streaming inference engine
│   ├── models/              # RUL, SHAP, and anomaly models
│   ├── pipeline.py          # End-to-end training pipeline
│   └── rag/                 # Retrieval and maintenance assistant
└── tests/                   # Unit and API tests
```

## 🗺️ Roadmap

- [x] Stages 1–14: data pipeline, models, explanations, health assessment, real-time inference, API, RAG assistant, and dashboard.
- [x] Evaluate on additional C-MAPSS subsets.
- [x] Add prediction intervals for RUL estimates.
- [x] Package the service for container deployment.

## ⚠️ Limitations

- C-MAPSS is simulated data and does not represent every field sensor, maintenance, or operating condition.
- Prediction intervals did not reach the 90% target overall or in three of the four RUL bands on the validation data.
- The health score's equal anomaly-risk and RUL-risk weighting is a heuristic, not a calibrated failure probability.
- The maintenance knowledge base is illustrative and must not replace approved manufacturer or site procedures.
- The recorded real-time and batch result files show a measurable RUL difference; the included artifacts do not demonstrate exact parity.

## 📝 License & Purpose

Educational portfolio project; not certified for real maintenance decisions.
