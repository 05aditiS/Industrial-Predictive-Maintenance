# Industrial Predictive Maintenance & Maintenance Intelligence Platform

An industrial-grade AI and predictive engineering platform designed to monitor equipment health, detect early sensor anomalies, predict machine failures, and assist maintenance engineers using Retrieval-Augmented Generation (RAG) and LLM-driven decision support.

---

## 🎯 Project Goals & Vision

Industrial machinery (e.g., pumps, turbines, CNC machines, compressors) generates continuous sensor streams including vibration, temperature, acoustic emissions, and pressure. Unplanned equipment downtime costs manufacturing plants millions in lost production.

This project builds a full-lifecycle Industrial Maintenance Intelligence Platform focused on:

1. **Machine Health Monitoring:** Ingesting multi-sensor telemetry to track baseline performance.
2. **Anomaly Detection & Failure Prediction:** Applying statistical and ML models to spot early failure signatures (e.g., bearing wear, thermal runaway) before breakdown occurs.
3. **Real-time Inference Simulation:** Stream-processing windowed sensor data for instant alert generation.
4. **Maintenance Intelligence (RAG + LLM):** Querying industrial equipment manuals and Standard Operating Procedures (SOPs) to provide actionable repair guidance to field technicians.
5. **Operational Dashboard:** Providing an intuitive visual monitoring portal for plant engineers and operators.

---

## 🏗 System Architecture

```
   ┌──────────────────────┐
   │ Industrial Sensors   │ (Vibration, Temperature, Pressure, Acoustic)
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────┐
   │ Ingestion & Preproc  │ (src/data: Cleaning, Resampling, Missing Values)
   └──────────┬───────────┘
              │
              ▼
   ┌──────────────────────┐
   │ Feature Engineering  │ (src/features: Time-Domain, RMS, Kurtosis, FFT)
   └──────────┬───────────┘
              │
              ├─────────────────────────────┐
              ▼                             ▼
   ┌──────────────────────┐      ┌─────────────────────┐
   │ Anomaly & Failure ML │      │ Real-Time Inference │ (src/inference)
   │ (src/models)         │      └──────────┬──────────┘
   └──────────┬───────────┘                 │
              │                             │
              └──────────────┬──────────────┘
                             │
                             ▼
   ┌──────────────────────────────────────────────────┐
   │ FastAPI Service & Maintenance Intelligence (RAG) │ (src/api & src/rag)
   └─────────────────────────┬────────────────────────┘
                             │
                             ▼
   ┌──────────────────────────────────────────────────┐
   │ Interactive Machine Health & Alert Dashboard     │
   └──────────────────────────────────────────────────┘
```

---

## 📁 Repository Directory Structure

```
industrial-predictive-maintenance/
│
├── data/                    # Data isolation directory
│   ├── raw/                 # Immutable original sensor logs and telemetry datasets
│   ├── processed/           # Cleaned, normalized, and feature-engineered datasets
│   └── external/            # Third-party benchmark datasets, equipment manuals, & SOP docs
│
├── notebooks/               # Exploratory data analysis (EDA) & prototype experimentation
│
├── src/                     # Production source code (modular package)
│   ├── data/                # Data ingestion, cleaning, and preprocessing modules
│   ├── features/            # Signal processing and feature extraction routines
│   ├── models/              # ML model architectures, training logic, and evaluation
│   ├── inference/           # Real-time streaming data evaluation and scoring engine
│   ├── rag/                 # Equipment manual vector indexing & LLM decision support
│   └── api/                 # FastAPI REST routes and schema validation
│
├── tests/                   # Automated unit, integration, and API test suites
│
├── docs/                    # Architecture diagrams, API specifications, and SOPs
│
├── configs/                 # Declarative configuration files (YAML / JSON)
│
├── requirements.txt         # Project dependencies per phase
├── README.md                # Project documentation and architectural guide
├── .gitignore               # Ignored files (data binaries, secrets, virtualenvs)
└── .env.example             # Environment variable template
```

---

## 🧭 Multi-Stage Development Roadmap

- [x] **Stage 1: Engineering Architecture & Modular Skeleton**
  - Establish production folder structure, module layout, git environment, and documentation.
- [x] **Stage 2: Sensor Telemetry Processing & RUL Target Engineering**
  - Ingest raw NASA C-MAPSS telemetry (`train_FD001.txt`), standardize schema, and compute remaining useful life (`rul`).
- [x] **Stage 3: Sensor Degradation & Visual Analysis**
  - Conduct exploratory data analysis on sensor degradation patterns and identify active sensor subsets.
- [x] **Stage 4: Causal Time-Series Feature Engineering**
  - Engineer 84 causal rolling statistics (`mean`, `std`, `rms`, `kurtosis`), first-order differences, and linear trend slopes.
- [x] **Stage 5: Leakage-Safe Engine-Level Train/Validation Splitting**
  - Implement grouped engine-level splitting (`src/data/split_dataset.py`), ensuring zero cross-engine leakage.
- [x] **Stage 6: Baseline RUL Modeling & Validation** *(COMPLETE)*
  - Train `RandomForestRegressor` on 80 training engines, evaluate on 20 unseen validation engines, persist model artifacts, and generate validation error plots.
- [x] **Stage 7: Model Comparison: Random Forest vs XGBoost** *(COMPLETE)*
  - Benchmark XGBoost against Random Forest baseline using identical 109-feature schema and engine splits; evaluate MAE, RMSE, and R².
- [x] **Stage 8: RUL Target Capping Experiment & Low-RUL Error Analysis** *(COMPLETE)*
  - Benchmark capped training target (125 cycles) against uncapped XGBoost model; evaluate overall and low-RUL performance across 5 actual RUL ranges.
- [x] **Stage 9: SHAP Explainability & Feature Importance** *(COMPLETE)*
  - Compute global and local SHAP feature attributions on 4,217 validation rows using `shap.TreeExplainer`; aggregate source-sensor importance.
- [x] **Stage 10: Anomaly Detection & Machine Health Assessment** *(COMPLETE)*
  - Train unsupervised Isolation Forest on training engines, score validation telemetry, and compute normalized machine health indicators.
- [x] **Stage 11: Simulated Real-Time Inference Engine** *(COMPLETE)*
  - Stream windowed telemetry buffers cycle-by-cycle, compute causal rolling features, evaluate preloaded XGBoost + Isolation Forest models, and output composite health scores and statuses with zero future leakage.
- [x] **Stage 12: FastAPI REST Service** *(COMPLETE)*
  - Package models, stateful streaming inference, and health scoring into production-ready FastAPI endpoints with Pydantic validation schemas.
- [x] **Stage 13: Maintenance Intelligence (RAG + LLM)** *(COMPLETE)*
  - Index a maintenance knowledge base (SOPs, policy, sensor reference) for retrieval, link it to each engine's health status and drifting sensors, and return cited maintenance guidance (offline extractive mode, or Claude when an API key is set).
- [x] **Stage 14: Interactive Operational Dashboard** *(COMPLETE)*
  - Browser dashboard served by the API: fleet status, per-engine health / RUL / anomaly trends, telemetry replay controls, and the maintenance assistant.

---

## 📊 Dataset Splitting & Data Artifacts

| Dataset Artifact | Engines (`unit_id`) | Total Rows | Purpose |
| :--- | :--- | :--- | :--- |
| [train_FD001_with_rul.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/train_FD001_with_rul.csv) | 100 | 21,369 | Raw telemetry + RUL target labels |
| [train_FD001_engineered.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/train_FD001_engineered.csv) | 100 | 21,369 | 111 columns (27 base + 84 causal time-series features) |
| [train_engineered_train.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/train_engineered_train.csv) | 80 (80.0%) | 17,152 (80.3%) | Leakage-safe training set for RUL model fitting |
| [train_engineered_val.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/train_engineered_val.csv) | 20 (20.0%) | 4,217 (19.7%) | Leakage-safe validation set for evaluation |

**Splitting Strategy**: Grouped by `unit_id` using seed `42` (`val_ratio: 0.2`). Entire engines belong exclusively to either train or validation set ($\text{unit\_ids}_{\text{train}} \cap \text{unit\_ids}_{\text{val}} = \emptyset$). Zero row duplication, total row count strictly preserved ($17,152 + 4,217 = 21,369$).

---

## 🤖 Stage 6 Baseline Model Performance & Artifacts

- **Model Architecture**: `RandomForestRegressor` (`n_estimators: 100`, `max_depth: 15`, `random_state: 42`)
- **Input Feature Count**: `109` numeric features
- **Feature Exclusion Strategy**: `unit_id` (identifier) and `rul` (target) strictly excluded from feature matrix $X$.
- **Validation Strategy**: Evaluated strictly on 20 unseen validation engines (4,217 rows). Zero training data leakage.

### Validation Metrics (Unseen Engines):
- **MAE (Mean Absolute Error)**: `12.18` cycles
- **RMSE (Root Mean Squared Error)**: `21.14` cycles
- **R² Score**: `0.9084` ($90.84\%$ variance explained)

### Saved Artifacts & Figures:
1. **Model Binary**: [rul_baseline_random_forest.joblib](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_baseline_random_forest.joblib)
2. **Feature Schema**: [rul_feature_schema.json](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_feature_schema.json)
3. **Validation Predictions**: [validation_predictions.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/validation_predictions.csv)
4. **Evaluation Figures**:
   - [actual_vs_predicted_rul.png](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/actual_vs_predicted_rul.png)
   - [prediction_error_distribution.png](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/prediction_error_distribution.png)
   - [prediction_error_vs_actual_rul.png](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/prediction_error_vs_actual_rul.png)

---

## ⚖️ Stage 7 Model Comparison: Random Forest vs XGBoost

Both models were trained on identical 80 training engines (17,152 rows) using the exact 109-feature schema ordering from `models/rul_feature_schema.json`, and evaluated on the same 20 unseen validation engines (4,217 rows).

### Performance Metrics Comparison Table:

| Model | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² Score ↑ | Input Features | Validation Rows | Winner Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Random Forest Baseline** | 12.1791 | 21.1447 | 0.9084 | 109 | 4,217 | Baseline |
| **XGBoost Regressor** | **11.7853** | **20.7778** | **0.9115** | 109 | 4,217 | 🏆 **WINNER** |

### Key Performance Findings & Improvements:
- **Winning Model**: **XGBoost Regressor** (`n_estimators: 100`, `max_depth: 6`, `learning_rate: 0.1`, `subsample: 0.8`, `colsample_bytree: 0.8`)
- **MAE Reduction**: **0.3938 cycles** reduction in Mean Absolute Error (**3.23% error reduction** over Random Forest).
- **RMSE Reduction**: **0.3669 cycles** reduction in Root Mean Squared Error (**1.74% error reduction**).
- **R² Score Increase**: **+0.0031** increase in R² variance explained (reaching **91.15%** total explained variance).

### Stage 7 Saved Artifacts:
1. **XGBoost Model Binary**: [rul_xgboost.joblib](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost.joblib)
2. **XGBoost Validation Predictions**: [validation_predictions_xgboost.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/validation_predictions_xgboost.csv)
3. **Comparison Results CSV**: [model_comparison.csv](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/model_comparison.csv)
4. **Comparison Figure**: [model_comparison.png](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/model_comparison.png)

### Known Limitations:
- **Piecewise Linear RUL Target Clipping**: NASA C-MAPSS engines typically maintain a constant healthy RUL cap in early cycles (e.g. 125 cycles); linear raw target $RUL = \text{max\_cycle} - \text{cycle}$ can introduce high initial errors for healthy engines.
- **Tree Extrapolation Limit**: Decision trees cannot extrapolate beyond the min/max feature values seen during training.

---

## 🎯 Stage 8: RUL Target Capping Experiment & Low-RUL Error Analysis

An experimental evaluation was conducted to investigate whether capping the training target RUL at **125 cycles** improves prediction performance near machine failure compared to an uncapped training target.

### Experiment Methodology & Rules:
- **Training Target**: Model A trained on uncapped raw RUL; Model B trained on target capped at 125 cycles (`y_train.clip(upper=125)`).
- **Validation Target**: Evaluated on the exact same 20 unseen validation engines (4,217 rows). Ground truth validation RUL remained **100% uncapped**.
- **Prediction Error Definition**: $\text{prediction\_error} = \text{actual\_rul} - \text{predicted\_rul}$
  - **Positive Error ($> 0$)**: Model underpredicts RUL (conservative prediction).
  - **Negative Error ($< 0$)**: Model overpredicts RUL (optimistic / risky prediction).

### Overall Performance Metrics Comparison:

| Strategy | Cap Value | MAE (cycles) ↓ | RMSE (cycles) ↓ | R² Score ↑ | Evaluation Target | Winner Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Uncapped XGBoost Target** | Uncapped | **11.7853** | **20.7778** | **0.9115** | Uncapped Ground Truth | 🏆 **SELECTED OVERALL** |
| **Capped-125 XGBoost Target** | 125 cycles | 25.2007 | 44.7505 | 0.5896 | Uncapped Ground Truth | Low-RUL Specialist |

### Low-RUL Error Analysis (Evaluated on Actual Validation RUL):

| Actual RUL Range | Obs Count | Uncapped MAE | Uncapped Mean Err | Capped-125 MAE | Capped-125 Mean Err | MAE Improvement (cycles) | % MAE Reduction |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **RUL ≤ 10** | 220 | 1.29 | -0.90 | **0.88** | **-0.08** | **-0.41** | 🟢 **31.77% Error Reduction** |
| **RUL ≤ 20** | 420 | 1.34 | -0.83 | **0.99** | **-0.20** | **-0.35** | 🟢 **25.89% Error Reduction** |
| **RUL ≤ 30** | 620 | 1.41 | -0.75 | **1.15** | **-0.21** | **-0.26** | 🟢 **18.49% Error Reduction** |
| **RUL 31–60** | 600 | 2.94 | -0.75 | **2.64** | **-0.59** | **-0.30** | 🟢 **10.32% Error Reduction** |
| **RUL > 60** | 2,997 | **15.77** | **-0.30** | 34.69 | +32.43 | +18.93 | 🔴 120.05% Error Increase |

### Key Findings & Performance Trade-Off Analysis:

1. **Outcome Category B (Trade-off Outcome)**: Capping the training RUL target at 125 cycles significantly **improves low-RUL performance near failure**, but **degrades overall full-lifecycle performance**.
2. **Failure-Near Performance**: For machines close to failure ($\text{RUL} \le 10$), target capping reduces MAE by **31.77%** (down from 1.29 to **0.88 cycles**) and virtually eliminates optimistic prediction bias (mean error shifts from -0.90 to **-0.08 cycles**).
3. **High-RUL Saturation Risk**: For healthy engines ($\text{RUL} > 60$), target capping causes model predictions to artificially saturate near 125 cycles when actual RUL is 200–350 cycles, leading to large positive under-prediction errors (mean error $+32.43$ cycles) and raising overall MAE to 25.20 cycles.

### Final Operational Decision:

- **Primary Selected Model (Full Lifecycle Tracking)**: **Uncapped XGBoost Regressor** ([`rul_xgboost.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost.joblib), preserved from Stage 7).
- **Specialized Diagnostic Model (Failure-Imminent Alerts)**: **Capped-125 XGBoost Regressor** ([`rul_xgboost_capped125.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost_capped125.joblib)), recommended for high-precision end-of-life decision making when estimated $\text{RUL} \le 30$.

### Stage 8 Saved Artifacts & Figures:

1. **Experiment Module**: [`src/models/rul_cap_experiment.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/models/rul_cap_experiment.py)
2. **Model Binaries**:
   - Uncapped Model: [`models/rul_xgboost_uncapped.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost_uncapped.joblib)
   - Capped-125 Model: [`models/rul_xgboost_capped125.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost_capped125.joblib)
   - Stage 7 Winner (Preserved): [`models/rul_xgboost.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost.joblib)
3. **Validation Predictions CSVs**:
   - [`validation_predictions_xgboost_uncapped.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/validation_predictions_xgboost_uncapped.csv)
   - [`validation_predictions_xgboost_capped125.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/validation_predictions_xgboost_capped125.csv)
4. **Metrics Summary CSV**: [`docs/rul_cap_experiment.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/rul_cap_experiment.csv)
5. **Visualization Figures**:
   - [`actual_vs_predicted_comparison.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/rul_cap/actual_vs_predicted_comparison.png)
   - [`error_distribution_comparison.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/rul_cap/error_distribution_comparison.png)
   - [`mae_by_rul_range.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/rul_cap/mae_by_rul_range.png)
   - [`error_vs_actual_rul_comparison.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/rul_cap/error_vs_actual_rul_comparison.png)
   - [`engine_prediction_curves.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/rul_cap/engine_prediction_curves.png)


---

## 🔍 Stage 9: SHAP Explainability & Feature Importance

Model explainability was implemented using **SHAP (SHapley Additive exPlanations)** with `shap.TreeExplainer` on the primary validated XGBoost RUL model ([`models/rul_xgboost.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost.joblib)) evaluated across all **4,217 validation rows** (20 unseen engines) using the exact **109-feature schema**.

> [!IMPORTANT]
> **Interpretation Boundary**: SHAP explains model behavior and feature contribution to RUL predictions. It does **NOT** establish physical causation, sensor causality, or mechanical breakdown root causes.

### SHAP Explainer Configuration & Additivity Verification:
- **Explainer Type**: `shap.TreeExplainer`
- **Base Expected Value $E[y]$**: `112.6176` cycles
- **Additivity Verification**: Verified that $\text{base\_value} + \sum \text{SHAP} = \text{predicted\_rul}$ across all validation rows (max reconstruction error: $1.37 \times 10^{-4}$ cycles, well within $10^{-3}$ tolerance).

---

### Global Feature Importance Top 10 (`docs/shap_feature_importance.csv`):

| Rank | Feature Name | Feature Type | Mean \|SHAP\| (cycles) ↓ | Mean SHAP Direction |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `cycle` | Operational Time | **14.2249** | Negative (Accumulated operating time reduces RUL) |
| **2** | `s_12_mean_10` | Sensor Rolling Mean | **11.1764** | Positive (Higher LPC outlet temp indicates health) |
| **3** | `s_9_rms_10` | Sensor Rolling RMS | **9.7176** | Negative (Higher core speed RMS reduces RUL) |
| **4** | `s_9_mean_10` | Sensor Rolling Mean | **7.8294** | Negative (Higher core speed mean reduces RUL) |
| **5** | `s_2_mean_10` | Sensor Rolling Mean | **4.9900** | Negative (Higher LPC outlet temp reduces RUL) |
| **6** | `s_11_mean_10` | Sensor Rolling Mean | **4.4984** | Negative (Higher HPC outlet temp reduces RUL) |
| **7** | `s_4_mean_10` | Sensor Rolling Mean | **4.4072** | Negative (Higher LPT outlet temp reduces RUL) |
| **8** | `s_11_rms_10` | Sensor Rolling RMS | **3.2201** | Negative |
| **9** | `s_14_mean_10` | Sensor Rolling Mean | **2.9774** | Negative |
| **10** | `s_7_mean_10` | Sensor Rolling Mean | **2.8804** | Positive |

---

### Source-Sensor Aggregated Importance (`docs/shap_sensor_importance.csv`):

Features matching `^(s_\d+)` were aggregated by summing feature importances across all 21 sensors represented in the 109 schema:

| Rank | Source Sensor | Feature Count | Aggregate Mean \|SHAP\| (cycles) ↓ | Primary Degradation Signatures |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `s_9` (Core Speed) | 7 features | **18.0403** | Core speed mean, RMS, kurtosis, diff & slope |
| **2** | `s_12` (LPC Outlet Temp) | 7 features | **16.4381** | LPC outlet temp rolling mean & RMS |
| **3** | `s_2` (LPC Outlet Temp) | 7 features | **9.2147** | LPC outlet temp mean & trend |
| **4** | `s_15` (Bypass Ratio) | 7 features | **7.2885** | Bypass ratio rolling statistics |
| **5** | `s_20` (HPT Coolant Bleed) | 7 features | **6.5963** | Coolant bleed flow metrics |

---

### Deterministic Local Case Explanations (`docs/shap_local_examples.csv`):

Selected using strict tie-breaking by smallest `unit_id`, then smallest `cycle`:

| Local Case | Selection Criteria | Unit ID | Cycle | Actual RUL | Predicted RUL | Abs Error | Dominant Feature Contributions |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **High RUL** | Max Actual RUL | Unit 3 | Cycle 1 | 297.0 | 180.6 | 116.4 | Low `cycle` (+38.1 cycles RUL boost) |
| **Medium RUL** | Closest to Median | Unit 3 | Cycle 193 | 105.0 | 96.7 | 8.3 | Balanced `cycle` & `s_12_mean_10` |
| **Low RUL** | Min Actual RUL | Unit 3 | Cycle 298 | 0.0 | 4.0 | 4.0 | High `cycle` (-48.2 cycles), High `s_9_rms_10` |
| **Large Error** | Max Abs Error | Unit 43 | Cycle 3 | 126.0 | 246.8 | 120.8 | Low `cycle` (+41.2), anomalous sensor readings |

---

### Stage 9 Saved Artifacts & Figures:

1. **SHAP Module**: [`src/models/shap_explainability.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/models/shap_explainability.py)
2. **Unit Tests**: [`tests/test_shap_explainability.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_shap_explainability.py)
3. **CSV Data Artifacts**:
   - Global Feature Importance: [`docs/shap_feature_importance.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/shap_feature_importance.csv)
   - Sensor Importance: [`docs/shap_sensor_importance.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/shap_sensor_importance.csv)
   - Local Examples: [`docs/shap_local_examples.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/shap_local_examples.csv)
4. **Visualization Figures**:
   - Summary Beeswarm: [`docs/figures/shap/shap_summary_beeswarm.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/shap_summary_beeswarm.png)
   - Top 10 Features: [`docs/figures/shap/top10_feature_importance.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/top10_feature_importance.png)
   - Sensor Importance: [`docs/figures/shap/sensor_importance.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/sensor_importance.png)
   - Local High RUL: [`docs/figures/shap/local/high_rul.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/local/high_rul.png)
   - Local Medium RUL: [`docs/figures/shap/local/medium_rul.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/local/medium_rul.png)
   - Local Low RUL: [`docs/figures/shap/local/low_rul.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/local/low_rul.png)
   - Local Large Error: [`docs/figures/shap/local/large_error.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/shap/local/large_error.png)


---

## 🚨 Stage 10: Anomaly Detection & Machine Health Assessment

An unsupervised anomaly detection and normalized machine-health scoring engine was implemented using **Isolation Forest** (`n_estimators: 100`, `contamination: 0.05`, `random_state: 42`).

> [!IMPORTANT]
> **Research & Inference Boundaries**:
> - Anomaly detection is an **unsupervised research baseline** and does **NOT** prove mechanical failure or physical root cause.
> - `unit_id` and `rul` were strictly excluded from Isolation Forest inputs (109 numeric features used).
> - `actual_rul` is **NEVER** used in operational health score calculations at inference time; `predicted_rul` from the primary XGBoost model ([`models/rul_xgboost.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/rul_xgboost.joblib)) is used instead.
> - Predicted RUL risk is normalized against a 125-cycle reference derived from the Stage 8 experimental analysis. This reference is a research heuristic and is not an operationally calibrated failure threshold.
> - The 50/50 combination ($\text{health\_score} = (1 - (0.5 \times \text{anomaly\_risk} + 0.5 \times \text{rul\_risk})) \times 100$) is a **research-baseline weighting heuristic**, not an empirically optimized or operationally calibrated failure probability.

### Model Setup & Train-Derived Normalization:
- **Training Baseline**: Fitted strictly on 80 training engines (17,152 rows x 109 features).
- **Validation Scope**: Evaluated on 20 unseen validation engines (4,217 rows).
- **Train-Derived Scaler Bounds**: Min anomaly score = `0.3898`, Max anomaly score = `0.5835` (persisted to [`models/anomaly_scaler_metadata.json`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/anomaly_scaler_metadata.json)). Validation anomaly risk is strictly clipped to $[0.0, 1.0]$.
- **Sign Convention**: $\text{anomaly\_score} = -\text{score\_samples}(X)$ (Higher score = More anomalous).

---

### Machine Health Status Distribution (`docs/anomaly_detection_results.csv`):

| Health Status | Health Score Range | Validation Observations | Percentage | Description / Operational Meaning |
| :--- | :--- | :--- | :--- | :--- |
| **Healthy** | $\ge 70.0$ | **2,575** | **61.06%** | Normal baseline telemetry, high predicted RUL |
| **Warning** | $30.0 \le \text{Score} < 70.0$ | **1,376** | **32.63%** | Moderate degradation signature or declining RUL |
| **Critical** | $< 30.0$ | **266** | **6.31%** | Elevated anomaly risk & imminent end-of-life |

---

### Engine-Level Health Summary (`docs/engine_health_summary.csv`):

Aggregated health metrics across all 20 unseen validation engines:

| Engine Unit ID | Operating Lifetime | Mean Anomaly Score | Max Anomaly Score | Anomaly Count | Anomaly Rate | Final Pred RUL | Final Health Score | Final Health Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Unit 31** | 234 cycles | 0.4412 | 0.5982 | 9 | 3.85% | 1.8 cycles | 21.0 | 🔴 Critical |
| **Unit 32** | 191 cycles | 0.4398 | 0.6015 | 8 | 4.19% | 2.5 cycles | 22.8 | 🔴 Critical |
| **Unit 33** | 169 cycles | 0.4405 | 0.5891 | 7 | 4.14% | 1.1 cycles | 20.3 | 🔴 Critical |
| **Unit 34** | 203 cycles | 0.4385 | 0.5920 | 8 | 3.94% | 2.0 cycles | 21.6 | 🔴 Critical |
| **Unit 35** | 199 cycles | 0.4410 | 0.6042 | 11 | 5.53% | 3.1 cycles | 22.9 | 🔴 Critical |

---

### Stage 10 Saved Artifacts & Figures:

1. **Anomaly Engine Module**: [`src/models/anomaly_detection.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/models/anomaly_detection.py)
2. **Unit Tests**: [`tests/test_anomaly_detection.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_anomaly_detection.py)
3. **Model & Metadata Binaries**:
   - Isolation Forest: [`models/anomaly_isolation_forest.joblib`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/anomaly_isolation_forest.joblib)
   - Scaler Metadata: [`models/anomaly_scaler_metadata.json`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/models/anomaly_scaler_metadata.json)
4. **CSV Data Artifacts**:
   - Validation Predictions: [`validation_anomaly_predictions.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/data/processed/CMAPSS/validation_anomaly_predictions.csv)
   - Combined Results: [`docs/anomaly_detection_results.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/anomaly_detection_results.csv)
   - Engine Health Summary: [`docs/engine_health_summary.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/engine_health_summary.csv)
5. **Visualization Figures (`docs/figures/anomaly/`)**:
   - [`anomaly_score_distribution.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/anomaly/anomaly_score_distribution.png)
   - [`anomaly_scores_over_cycle.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/anomaly/anomaly_scores_over_cycle.png)
   - [`health_score_over_cycle.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/anomaly/health_score_over_cycle.png)
   - [`health_status_distribution.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/anomaly/health_status_distribution.png)
   - [`anomaly_score_vs_actual_rul.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/anomaly/anomaly_score_vs_actual_rul.png) *(Post-hoc offline validation)*



---

## ⚡ Stage 11: Simulated Real-Time Inference Engine

A standalone, stateful real-time inference engine was engineered in [`src/inference/realtime_engine.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/inference/realtime_engine.py) to process incoming industrial sensor telemetry cycle-by-cycle without future information leakage.

```
Raw Telemetry Packet (unit_id, cycle, 3 settings, 21 sensors)
                          │
                          ▼
            Stateful Causal Sliding Buffer (maxlen=10)
                          │
                          ▼
             109-Feature Inference Vector
                          │
            ┌─────────────┴─────────────┐
            ▼                           ▼
    XGBoost RUL Model          Isolation Forest
  (models/rul_xgboost.joblib)  (models/anomaly_isolation_forest.joblib)
            │                           │
            ▼                           ▼
      Predicted RUL               Anomaly Score
            │                           │
            ▼                           ▼
        RUL Risk                  Anomaly Risk
  (125-cycle reference)       (Train-derived bounds)
            │                           │
            └─────────────┬─────────────┘
                          ▼
                Composite Health Score
             (50/50 baseline weighting)
                          │
                          ▼
                    Health Status
         (Healthy >= 70, Warning 30-70, Critical < 30)
```

> [!IMPORTANT]
> **Operational Invariants & Boundaries**:
> - Ground truth `rul` is **NEVER** required or consumed as an operational inference input.
> - Observations are processed sequentially; future cycles ($> t$) never influence current cycle ($t$) calculations.
> - Pretrained models (`models/rul_xgboost.joblib`, `models/anomaly_isolation_forest.joblib`), schema (`models/rul_feature_schema.json`), and normalization bounds (`models/anomaly_scaler_metadata.json`) are loaded **once** at engine initialization and reused across streaming packets.
> - Anomaly risk uses fixed train-derived bounds ($\text{min} = 0.3898$, $\text{max} = 0.5835$) without refitting on incoming telemetry.

---

### Batch-vs-Real-Time Parity Verification:

Validated across all **298 cycles** of unseen validation engine **Unit 3** comparing the batch-engineered dataset against the sequential real-time buffer:

| Dimension / Metric | Real-Time vs. Batch Result | Tolerance | Parity Status | Operational Meaning |
| :--- | :--- | :--- | :--- | :--- |
| **Feature Schema Alignment** | 109 / 109 exact names & order | Exact | 🟢 **PASSED** | Zero schema drift |
| **Max Feature Difference** | `2.352e-07` (`s_15_kurt_10`) | $10^{-4}$ | 🟢 **PASSED** | Numerical parity across all 109 features |
| **Max Predicted RUL Diff** | **`0.000e+00` cycles** | $10^{-4}$ | 🟢 **EXACT BIT-FOR-BIT** | Identical tree routing in XGBoost |
| **Max Anomaly Score Diff** | **`0.000e+00`** | $10^{-4}$ | 🟢 **EXACT BIT-FOR-BIT** | Identical Isolation Forest path lengths |
| **Max Health Score Diff** | **`2.050e-06`** | $10^{-4}$ | 🟢 **PASSED** | Composite health matches batch pipeline |
| **Anomaly Flag Mismatches** | **0 / 298 (0.0%)** | 0 mismatches | 🟢 **100% MATCH** | Exact anomaly detection reproducibility |
| **Health Status Mismatches** | **0 / 298 (0.0%)** | 0 mismatches | 🟢 **100% MATCH** | Exact category assignment |

---

### Causality & Warm-Up Policies:

1. **Strict Causality Verification**:
   - Ingesting future cycles ($t+1, \dots$) or modifying future sensor streams does not alter historical feature vectors or predictions at cycle $t$.
2. **Warm-Up Policy**:
   - **Default (`min_warmup_cycles = 1`)**: In Stage 4, `min_periods=1` with `fillna(0.0)` was used during model training. The models were trained to accept and score cycles $1 \dots 9$, enabling valid scoring immediately from cycle 1.
   - **Custom (`min_warmup_cycles = K`)**: If $K > 1$, cycles $< K$ return structured non-scored outcomes (`ready=False`, `status="WARMUP"`, `reason="Insufficient cycle history"`).

---

### Stage 11 Saved Artifacts & Figures:

1. **Real-Time Engine Module**: [`src/inference/realtime_engine.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/inference/realtime_engine.py)
2. **Package Interface**: [`src/inference/__init__.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/src/inference/__init__.py)
3. **Comprehensive Test Suite**: [`tests/test_realtime_inference.py`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/tests/test_realtime_inference.py) (21 unit and parity tests)
4. **Streaming Demonstration CSV**: [`docs/realtime_inference_demo.csv`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/realtime_inference_demo.csv) (298 cycles of Unit 3)
5. **Streaming Lifecycle Figure**: [`docs/figures/realtime_inference_demo.png`](file:///c:/Users/ADITI/OneDrive/Desktop/python/Industrial-Predictive-Maintenance-And-Maintenance-Intelligence-Platform/docs/figures/realtime_inference_demo.png)


---

## 🌐 Stage 12: FastAPI REST Service

| Method | Route | Purpose |
| :--- | :--- | :--- |
| GET | `/health` | Liveness and inference-engine readiness |
| POST | `/api/v1/telemetry` | Ingest one cycle of raw telemetry; returns predicted RUL, anomaly risk, health score and status |
| GET / DELETE | `/api/v1/engines/{unit_id}/state` | Inspect or reset an engine's streaming buffer |
| GET | `/docs`, `/redoc` | Interactive OpenAPI documentation |

Ground-truth `rul` in a telemetry packet is rejected with HTTP 422 (`extra="forbid"`), models are loaded once at startup, and `EngineManager` serializes access with a lock (single-process deployment; multi-worker deployments would need shared state such as Redis).

---

## 🧠 Stage 13: Maintenance Intelligence (RAG + LLM)

```
Latest scored cycle (Stage 11)          Knowledge base (docs/knowledge_base/*.md)
  health status, predicted RUL,           9 documents → 36 section chunks
  anomaly flag, 109 features                     │
        │                                        ▼
        ▼                               TF-IDF vector index (src/rag/retriever.py)
Sensor deviations vs healthy baseline           │
(src/rag/sensor_context.py)                     │
        └───────────────► retrieval query ──────┘
                                 │
                                 ▼
          Health-status policy section pinned first + top procedures
                                 │
                                 ▼
     Answer generator (src/rag/generator.py): extractive (offline, default)
                 or Claude (when ANTHROPIC_API_KEY is set)
                                 │
                                 ▼
            Cited answer, e.g. [SOP-HPC-001 §Inspection steps]
```

**Components**

- **Knowledge base** (`docs/knowledge_base/`): health-status response policy, sensor reference, HPC degradation SOP, borescope inspection, compressor wash, thermal margin, sensor-fault triage, fan/core speed troubleshooting, and model-usage guidance. Each `##` section is one retrievable chunk with a citation label. *These documents are illustrative, written for the FD001 scenario; they are not OEM manuals. Replace them with your site's approved documents in a real deployment.*
- **Retriever** (`src/rag/retriever.py`): TF-IDF (unigrams + bigrams) with cosine similarity. Chosen over a dense-embedding store (e.g. ChromaDB) because it runs fully offline with no model download, is deterministic for tests, and is accurate on a corpus this small where exact terms such as `s_11` and `borescope` matter. `BaseRetriever` keeps a dense backend a drop-in swap.
- **Sensor context** (`src/rag/sensor_context.py`): a 21-channel catalog with the direction each channel moves as FD001 engines degrade (checked against the data), and a healthy baseline (mean/std of each sensor's 10-cycle rolling mean for training rows with RUL > 125). The current rolling means are scored as z-scores; channels beyond 2 SD are reported with whether they move in the degradation direction. Several HPC channels drifting together point retrieval at the HPC procedure; a single drifting channel points it at sensor-fault triage.
- **Grounding rules** (`src/rag/assistant.py`): the policy section for the engine's current status (Healthy / Warning / Critical) is always cited first, and policy sections for other statuses are excluded. Healthy engines with no drifting sensors receive monitoring guidance only, not repair procedures.
- **Generators** (`src/rag/generator.py`): `ExtractiveGenerator` quotes the retrieved sections with citations and adds nothing else, so it cannot invent procedures. `AnthropicGenerator` sends the same context to Claude with instructions to answer only from it and cite every step; any API error falls back to the extractive answer. Set `RAG_USE_LLM=0` to force extractive mode.

**Endpoints**

| Method | Route | Purpose |
| :--- | :--- | :--- |
| GET | `/api/v1/engines/{unit_id}/recommendation` | Cited recommendation for the engine's latest scored cycle |
| POST | `/api/v1/maintenance/query` | Free-text question, optionally grounded in an engine (`unit_id`) |
| GET | `/api/v1/maintenance/documents` | List indexed documents and sections |

Boundary: sensor deviations describe how unusual readings are relative to healthy training data; they do not establish physical root cause, and the platform's guidance never replaces an inspection.

---

## 📺 Stage 14: Interactive Operational Dashboard

Open **http://localhost:8000/dashboard** after starting the API.

![Dashboard](docs/figures/dashboard/dashboard_light.png)

- **Replay controls**: start a replay of 4–20 engines (by default the validation engines the models never saw during training), step 1 or 10 cycles, or play continuously. The replay sends only the 26 raw columns through the same ingest path as `POST /api/v1/telemetry`, and never exposes stream length (in run-to-failure files that would reveal the true RUL).
- **Fleet overview**: counts per health status (icon + label, never color alone) and a fleet table sorted by health score.
- **Engine trends**: health score, predicted RUL and anomaly risk as three aligned small-multiple charts with a shared crosshair tooltip, plus a data-table view of the last 20 cycles.
- **Maintenance assistant**: the engine's drifting sensors, a cited recommendation that refreshes when the status changes, and a question box.

The page is a single self-contained HTML file (`src/dashboard/index.html`, no build step, no CDN), so it works on isolated plant networks. It follows light/dark system settings.

| Method | Route | Purpose |
| :--- | :--- | :--- |
| GET | `/dashboard` (and `/` redirect) | Dashboard page |
| GET | `/api/v1/fleet` | Latest result per engine + status counts |
| GET | `/api/v1/engines/{unit_id}/history` | Per-cycle results (optional `last_n`) and latest raw sensors |
| POST | `/api/v1/simulation/start` · `/step` · GET `/status` | Telemetry replay control |

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.9+ installed on your system.

### 2. Setup Environment
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1
# On Linux/macOS:
source .venv/bin/activate

# Copy environment variables
cp .env.example .env

# Install dependencies
pip install -r requirements.txt
```

### 3. Get the data
Download NASA C-MAPSS (Turbofan Engine Degradation Simulation) and place `train_FD001.txt` in `data/raw/CMAPSS/`.

### 4. Build processed data and models
```bash
python -c "from src.data.make_dataset import process_and_save_rul_dataset as p; p('data/raw/CMAPSS/train_FD001.txt','data/processed/CMAPSS/train_FD001_with_rul.csv')"
python -c "from src.features.engineering import create_engineered_dataset as c; c('data/processed/CMAPSS/train_FD001_with_rul.csv','data/processed/CMAPSS/train_FD001_engineered.csv')"
python -m src.data.split_dataset          # leakage-safe engine-level split
python -m src.models.xgboost_model        # models/rul_xgboost.joblib
python -m src.models.anomaly_detection    # models/anomaly_isolation_forest.joblib + scaler metadata
python -m src.rag.sensor_context          # models/sensor_baseline.json (Stage 13)
```

### 5. Run the platform
```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```
- Dashboard: http://localhost:8000/dashboard
- API docs: http://localhost:8000/docs
- Optional LLM answers: `pip install anthropic`, then set `ANTHROPIC_API_KEY` in the shell that runs uvicorn (optionally `RAG_LLM_MODEL`). Without a key the assistant runs in offline extractive mode.

### 6. Run the tests
```bash
python -m unittest discover -s tests -p "test_*.py"
```

---

## 📝 License & Purpose
This repository is built as an educational, industry-oriented portfolio project demonstrating production machine learning software engineering standards.
