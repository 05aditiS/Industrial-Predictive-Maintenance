"""
End-to-End Training Pipeline (`src.pipeline`)
---------------------------------------------
Runs every step needed by the API, in order, from the raw C-MAPSS file:

1. RUL labels                      data/processed/CMAPSS/train_FD001_with_rul.csv
2. Causal feature engineering      data/processed/CMAPSS/train_FD001_engineered.csv
3. Engine-level train/val split    train_engineered_train.csv / _val.csv
4. XGBoost RUL model               models/rul_xgboost.joblib
5. Isolation Forest + health score models/anomaly_isolation_forest.joblib (+ metadata)
6. RUL prediction intervals        models/rul_interval_model.joblib
7. Healthy sensor baseline         models/sensor_baseline.json
8. Official test-set benchmark     docs/subset_benchmark.csv (only for C-MAPSS subsets
                                   whose train/test/RUL files are in data/raw/CMAPSS/)

Used by the Docker `train` service so the models are pickled with the same
library versions that serve them.

Usage:
    python -m src.pipeline
    python -m src.pipeline --raw data/raw/CMAPSS/train_FD001.txt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")

PROCESSED = PROJECT_ROOT / "data" / "processed" / "CMAPSS"


def run(raw_path: Path) -> None:
    from src.data.make_dataset import process_and_save_rul_dataset
    from src.data.split_dataset import split_and_save_dataset
    from src.features.engineering import create_engineered_dataset
    from src.models.anomaly_detection import run_anomaly_pipeline
    from src.models.rul_intervals import run_interval_pipeline
    from src.models.xgboost_model import run_xgboost_pipeline
    from src.models.subset_benchmark import SUBSETS, run_subset_benchmark
    from src.rag.sensor_context import build_sensor_baseline

    if not raw_path.exists():
        raise SystemExit(
            f"Raw dataset not found: {raw_path}\n"
            "Download NASA C-MAPSS and place train_FD001.txt in data/raw/CMAPSS/."
        )

    steps = [
        ("RUL labels", lambda: process_and_save_rul_dataset(raw_path, PROCESSED / "train_FD001_with_rul.csv")),
        ("Feature engineering", lambda: create_engineered_dataset(
            PROCESSED / "train_FD001_with_rul.csv", PROCESSED / "train_FD001_engineered.csv")),
        ("Engine-level split", split_and_save_dataset),
        ("XGBoost RUL model", run_xgboost_pipeline),
        ("Anomaly detection", run_anomaly_pipeline),
        ("RUL prediction intervals", run_interval_pipeline),
        ("Sensor baseline", build_sensor_baseline),
    ]
    data_dir = raw_path.parent
    available = [s for s in SUBSETS if all((data_dir / f"{p}_{s}.txt").exists() for p in ("train", "test", "RUL"))]
    if available:
        steps.append(("Official test-set benchmark " + ", ".join(available),
                      lambda: run_subset_benchmark(data_dir, available)))
    else:
        print("[i] Official test-set benchmark skipped: add test_FD00x.txt and RUL_FD00x.txt "
              "to data/raw/CMAPSS/ to enable it.")
    for i, (name, fn) in enumerate(steps, start=1):
        start = time.time()
        print(f"\n[{i}/{len(steps)}] {name} ...", flush=True)
        fn()
        print(f"[{i}/{len(steps)}] {name} done in {time.time() - start:.1f}s", flush=True)
    print("\n[OK] Pipeline complete. Start the API with: uvicorn src.api.main:app --port 8000")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all models needed by the API.")
    parser.add_argument(
        "--raw", type=Path, default=PROJECT_ROOT / "data" / "raw" / "CMAPSS" / "train_FD001.txt",
        help="Path to the raw C-MAPSS training file.",
    )
    args = parser.parse_args()
    run(args.raw)


if __name__ == "__main__":
    main()
