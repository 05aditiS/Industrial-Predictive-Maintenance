"""
RUL Prediction Intervals (`src.models.rul_intervals`)
-----------------------------------------------------
Adds a calibrated uncertainty range to every RUL prediction using
Conformalized Quantile Regression (CQR).

Method
1. The 80 training engines are split again at engine level into a *fit* set
   (64 engines) and a *calibration* set (16 engines). Validation engines are
   never touched until the final evaluation.
2. One XGBoost model with the quantile loss (`reg:quantileerror`) is trained on
   the fit engines to predict the lower (alpha/2), median and upper (1 - alpha/2)
   quantiles of RUL.
3. On the calibration engines, the conformity score
       E = max(q_low - y, y - q_high)
   is computed for every row. Calibration is done separately per band of the
   predicted median RUL (Mondrian conformal prediction): for each band the
   offset Q_b is the ceil((n+1)(1-alpha))/n empirical quantile of E. This keeps
   intervals narrow near failure, where the model is accurate, instead of
   inflating them with the larger errors of early-life cycles. Bands with too
   few calibration rows fall back to the global offset.
   The final interval is [q_low - Q_b, q_high + Q_b], clipped at 0.
4. Coverage and width are measured on the 20 validation engines.

Because quantile models learn how uncertainty changes with the engine's state,
the intervals are wide early in life (little evidence of wear) and narrow near
failure, which is the behaviour maintenance planning needs.

Caveat: split conformal prediction guarantees coverage when calibration and
test rows are exchangeable. Cycles from the same engine are correlated, so the
guarantee is approximate; this is why empirical coverage on unseen engines is
reported, overall and per RUL band.

Usage:
    python -m src.models.rul_intervals
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xgboost import XGBRegressor

from src.models.xgboost_model import load_feature_schema

DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_train.csv"
DEFAULT_VAL_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"
DEFAULT_SCHEMA_PATH = PROJECT_ROOT / "models" / "rul_feature_schema.json"
DEFAULT_POINT_MODEL_PATH = PROJECT_ROOT / "models" / "rul_xgboost.joblib"
DEFAULT_INTERVAL_MODEL_PATH = PROJECT_ROOT / "models" / "rul_interval_model.joblib"
DEFAULT_METRICS_JSON = PROJECT_ROOT / "docs" / "rul_interval_metrics.json"
DEFAULT_COVERAGE_CSV = PROJECT_ROOT / "docs" / "rul_interval_coverage.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures" / "intervals"

# Bands of the predicted median RUL used for Mondrian calibration.
CALIBRATION_BAND_EDGES: Sequence[float] = (30.0, 60.0, 125.0)
MIN_ROWS_PER_BAND = 50

# Quantile loss learns slowly with few trees, so the interval model uses its own
# settings instead of the point model's 100-tree configuration.
DEFAULT_QUANTILE_PARAMS: Dict[str, Any] = {
    "n_estimators": 800,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 5,
    "n_jobs": -1,
}

RUL_BANDS: Sequence[Tuple[str, float, float]] = (
    ("RUL <= 30", -np.inf, 30),
    ("RUL 31-60", 30, 60),
    ("RUL 61-125", 60, 125),
    ("RUL > 125", 125, np.inf),
)


# ----------------------------------------------------------------------
# Core helpers
# ----------------------------------------------------------------------

def split_fit_calibration_units(
    unit_ids: Sequence[int], calibration_ratio: float = 0.2, seed: int = 42
) -> Tuple[list, list]:
    """Engine-level split of the training engines into fit and calibration sets."""
    units = np.array(sorted(set(int(u) for u in unit_ids)))
    rng = np.random.RandomState(seed)
    shuffled = rng.permutation(units)
    n_cal = max(1, int(round(len(units) * calibration_ratio)))
    cal = sorted(int(u) for u in shuffled[:n_cal])
    fit = sorted(int(u) for u in shuffled[n_cal:])
    return fit, cal


def conformal_offset(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile of the conformity scores."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("Calibration set is empty.")
    # k-th smallest score with k = ceil((n + 1)(1 - alpha)); capped at the maximum.
    k = min(n, math.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[k - 1])


def _band_offsets(bundle: Dict[str, Any], median: np.ndarray) -> np.ndarray:
    edges = bundle.get("band_edges")
    offsets = bundle.get("band_offsets")
    if not edges or not offsets:
        return np.full(len(median), bundle["conformal_offset"])
    bins = np.digitize(median, edges)
    return np.array([offsets[int(b)] for b in bins], dtype=float)


def predict_interval(
    bundle: Dict[str, Any],
    X: pd.DataFrame,
    point: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns calibrated (lower, upper) RUL bounds for the rows in X.

    If ``point`` predictions are given, the interval is widened where needed so
    that it always contains the point estimate shown to the user.
    """
    q = np.asarray(bundle["model"].predict(X[bundle["feature_schema"]])).reshape(len(X), -1)
    q_low, q_high = np.minimum(q[:, 0], q[:, -1]), np.maximum(q[:, 0], q[:, -1])
    median = q[:, q.shape[1] // 2]
    offset = _band_offsets(bundle, median)
    lower = q_low - offset
    upper = q_high + offset
    if point is not None:
        point = np.asarray(point, dtype=float)
        lower = np.minimum(lower, point)
        upper = np.maximum(upper, point)
    lower = np.clip(lower, 0.0, None)
    upper = np.clip(upper, 0.0, None)
    return lower, upper


def coverage_report(y: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> pd.DataFrame:
    """Coverage and mean width overall and per true-RUL band."""
    y = np.asarray(y, dtype=float)
    rows = []
    bands = [("All", -np.inf, np.inf)] + list(RUL_BANDS)
    for name, lo, hi in bands:
        mask = (y > lo) & (y <= hi)
        if not mask.any():
            continue
        inside = (y[mask] >= lower[mask]) & (y[mask] <= upper[mask])
        rows.append(
            {
                "rul_band": name,
                "rows": int(mask.sum()),
                "coverage": float(inside.mean()),
                "mean_width": float((upper[mask] - lower[mask]).mean()),
                "median_width": float(np.median(upper[mask] - lower[mask])),
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# Training pipeline
# ----------------------------------------------------------------------

def train_interval_model(
    df_train: pd.DataFrame,
    feature_schema: Sequence[str],
    alpha: float = 0.1,
    calibration_ratio: float = 0.2,
    seed: int = 42,
    xgb_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fits the quantile model on fit engines and calibrates it on held-out engines."""
    fit_units, cal_units = split_fit_calibration_units(df_train["unit_id"].unique(), calibration_ratio, seed)
    fit_df = df_train[df_train["unit_id"].isin(fit_units)]
    cal_df = df_train[df_train["unit_id"].isin(cal_units)]

    params = dict(DEFAULT_QUANTILE_PARAMS)
    params.update(xgb_params or {})
    for key in ("objective", "quantile_alpha", "eval_metric"):
        params.pop(key, None)
    params.setdefault("random_state", seed)
    quantiles = np.array([alpha / 2, 0.5, 1 - alpha / 2])
    model = XGBRegressor(objective="reg:quantileerror", quantile_alpha=quantiles, **params)
    model.fit(fit_df[list(feature_schema)], fit_df["rul"])

    q_cal = np.asarray(model.predict(cal_df[list(feature_schema)])).reshape(len(cal_df), -1)
    y_cal = cal_df["rul"].to_numpy(dtype=float)
    scores = np.maximum(q_cal[:, 0] - y_cal, y_cal - q_cal[:, -1])
    offset = conformal_offset(scores, alpha)

    # Mondrian calibration per band of predicted median RUL.
    edges = list(CALIBRATION_BAND_EDGES)
    bins = np.digitize(q_cal[:, 1], edges)
    band_offsets, band_rows = [], []
    for b in range(len(edges) + 1):
        mask = bins == b
        band_rows.append(int(mask.sum()))
        band_offsets.append(conformal_offset(scores[mask], alpha) if mask.sum() >= MIN_ROWS_PER_BAND else offset)

    return {
        "model": model,
        "alpha": float(alpha),
        "quantiles": quantiles.tolist(),
        "conformal_offset": offset,
        "feature_schema": list(feature_schema),
        "fit_units": fit_units,
        "calibration_units": cal_units,
        "calibration_rows": int(len(cal_df)),
        "band_edges": edges,
        "band_offsets": band_offsets,
        "band_calibration_rows": band_rows,
        "method": "Mondrian conformalized quantile regression (XGBoost reg:quantileerror)",
    }


def plot_interval_figures(
    df_val: pd.DataFrame, lower: np.ndarray, upper: np.ndarray, point: np.ndarray,
    coverage: pd.DataFrame, alpha: float, figures_dir: Path,
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    blue, ink, muted, grid = "#257de0", "#191919", "#666666", "#e7e7e7"

    # 1. Example engine trajectories with interval band
    units = sorted(df_val["unit_id"].unique())[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharey=False)
    for ax, unit in zip(axes.ravel(), units):
        m = (df_val["unit_id"] == unit).to_numpy()
        cyc = df_val.loc[m, "cycle"].to_numpy()
        ax.fill_between(cyc, lower[m], upper[m], color=blue, alpha=0.18, linewidth=0,
                        label=f"{int((1 - alpha) * 100)}% prediction interval")
        ax.plot(cyc, point[m], color=blue, linewidth=2, label="Predicted RUL")
        ax.plot(cyc, df_val.loc[m, "rul"], color=ink, linewidth=1.5, linestyle="--", label="True RUL")
        ax.set_title(f"Validation engine {unit}", fontsize=11, color=ink, loc="left")
        ax.set_xlabel("Cycle", color=muted)
        ax.set_ylabel("RUL (cycles)", color=muted)
        ax.grid(color=grid, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=9)
    fig.suptitle("Predicted RUL with calibrated prediction intervals (unseen engines)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(figures_dir / "rul_interval_examples.png", dpi=140)
    plt.close(fig)

    # 2. Coverage and width per RUL band (two separate panels, one axis each)
    bands = coverage[coverage["rul_band"] != "All"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.bar(bands["rul_band"], bands["coverage"] * 100, color=blue, width=0.6)
    ax1.axhline((1 - alpha) * 100, color=ink, linestyle="--", linewidth=1)
    ax1.set_ylim(0, 105)
    ax1.set_title(f"Empirical coverage (%) · dashed line = {int((1 - alpha) * 100)}% target",
                  loc="left", fontsize=11)
    for i, v in enumerate(bands["coverage"] * 100):
        ax1.text(i, v / 2, f"{v:.1f}", ha="center", va="center", color="white", fontsize=10)
    ax2.bar(bands["rul_band"], bands["mean_width"], color=blue, width=0.6)
    ax2.set_title("Mean interval width (cycles)", loc="left", fontsize=11)
    for i, v in enumerate(bands["mean_width"]):
        ax2.text(i, v + 1, f"{v:.0f}", ha="center", va="bottom", color=ink, fontsize=9)
    for ax in (ax1, ax2):
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("True RUL band", color=muted)
    fig.tight_layout()
    fig.savefig(figures_dir / "rul_interval_coverage.png", dpi=140)
    plt.close(fig)


def run_interval_pipeline(
    train_path: Union[str, Path] = DEFAULT_TRAIN_PATH,
    val_path: Union[str, Path] = DEFAULT_VAL_PATH,
    schema_path: Union[str, Path] = DEFAULT_SCHEMA_PATH,
    point_model_path: Union[str, Path] = DEFAULT_POINT_MODEL_PATH,
    output_model_path: Union[str, Path] = DEFAULT_INTERVAL_MODEL_PATH,
    metrics_json_path: Union[str, Path] = DEFAULT_METRICS_JSON,
    coverage_csv_path: Union[str, Path] = DEFAULT_COVERAGE_CSV,
    figures_dir: Union[str, Path] = DEFAULT_FIGURES_DIR,
    alpha: float = 0.1,
    make_figures: bool = True,
) -> Dict[str, Any]:
    """Trains, calibrates, evaluates and saves the interval model."""
    schema = load_feature_schema(schema_path)
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path).sort_values(["unit_id", "cycle"]).reset_index(drop=True)

    bundle = train_interval_model(df_train, schema, alpha=alpha)

    point = np.asarray(joblib.load(point_model_path).predict(df_val[schema]), dtype=float)
    lower, upper = predict_interval(bundle, df_val, point=point)
    coverage = coverage_report(df_val["rul"].to_numpy(), lower, upper)
    overall = coverage.iloc[0]

    bundle["validation"] = {
        "rows": int(overall["rows"]),
        "engines": int(df_val["unit_id"].nunique()),
        "target_coverage": 1 - alpha,
        "coverage": float(overall["coverage"]),
        "mean_width": float(overall["mean_width"]),
    }

    output_model_path = Path(output_model_path)
    output_model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output_model_path)

    metrics = {
        "method": bundle["method"],
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "fit_engines": len(bundle["fit_units"]),
        "calibration_engines": len(bundle["calibration_units"]),
        "calibration_rows": bundle["calibration_rows"],
        "conformal_offset_cycles": bundle["conformal_offset"],
        "band_edges_predicted_rul": bundle["band_edges"],
        "band_offsets_cycles": bundle["band_offsets"],
        "validation": bundle["validation"],
        "by_rul_band": coverage.to_dict(orient="records"),
    }
    Path(metrics_json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_json_path).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    coverage.to_csv(coverage_csv_path, index=False)

    if make_figures:
        plot_interval_figures(df_val, lower, upper, point, coverage, alpha, Path(figures_dir))

    print("=" * 60)
    print("RUL PREDICTION INTERVALS (Conformalized Quantile Regression)")
    print("=" * 60)
    print(f"Fit engines: {len(bundle['fit_units'])} | Calibration engines: {len(bundle['calibration_units'])} "
          f"({bundle['calibration_rows']:,} rows)")
    print(f"Global conformal offset: {bundle['conformal_offset']:.2f} cycles | "
          f"per-band offsets: {[round(o, 2) for o in bundle['band_offsets']]}")
    print(coverage.round(3).to_string(index=False))
    print(f"[OK] Saved interval model to {output_model_path}")
    return metrics


if __name__ == "__main__":
    run_interval_pipeline()
