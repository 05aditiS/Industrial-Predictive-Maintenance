"""
C-MAPSS Multi-Subset Benchmark (`src.models.subset_benchmark`)
--------------------------------------------------------------
Evaluates the RUL modelling approach on all four C-MAPSS subsets using the
official NASA protocol: train on every engine in `train_FD00x.txt`, predict
RUL at the last available cycle of every engine in `test_FD00x.txt`, and
compare with the ground truth in `RUL_FD00x.txt`.

| Subset | Operating conditions | Fault modes        |
| ------ | -------------------- | ------------------ |
| FD001  | 1                    | HPC                |
| FD002  | 6                    | HPC                |
| FD003  | 1                    | HPC + fan          |
| FD004  | 6                    | HPC + fan          |

Multi-condition handling
Sensor levels in FD002/FD004 jump between six operating conditions, which
hides the slow degradation trend. Each row is assigned an operating condition
from its rounded settings (setting_1, setting_3), and every sensor is
z-normalised with the mean and standard deviation of *its condition in the
training set*. Test data is normalised with the same training statistics, so
no test information is used. For single-condition subsets this reduces to a
global affine rescaling, which does not change tree-model predictions.

Features
Per-engine causal features from `src.features.engineering` on the normalised
sensors (10-cycle rolling mean, std, RMS, kurtosis, difference, slope), plus
cycle, the three settings, the condition id and the normalised raw sensors.

Targets
Both the project's uncapped RUL target and the common piecewise-linear target
capped at 125 cycles are trained; both are scored against the true (uncapped)
test RUL.

Metrics
RMSE, MAE and the asymmetric PHM08 scoring function
    s = sum(exp(-d/13) - 1) for d < 0,  sum(exp(d/10) - 1) for d >= 0,
    d = predicted - true,
which penalises late (over-optimistic) predictions more than early ones.

Usage:
    python -m src.models.subset_benchmark
    python -m src.models.subset_benchmark --data-dir data/raw/CMAPSS --subsets FD001 FD002
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from xgboost import XGBRegressor

from src.data.make_dataset import calculate_rul, load_raw_cmapss_data
from src.features.engineering import (
    DEFAULT_SENSOR_COLUMNS,
    add_causal_rolling_features,
    add_difference_features,
    add_trend_features,
)
from src.models.xgboost_model import load_xgboost_config

DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "CMAPSS"
DEFAULT_RESULTS_CSV = PROJECT_ROOT / "docs" / "subset_benchmark.csv"
DEFAULT_PREDICTIONS_CSV = PROJECT_ROOT / "docs" / "subset_benchmark_predictions.csv"
DEFAULT_ABLATION_CSV = PROJECT_ROOT / "docs" / "subset_benchmark_ablation.csv"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures" / "subsets"
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
SUBSET_INFO = {
    "FD001": {"conditions": 1, "fault_modes": "HPC"},
    "FD002": {"conditions": 6, "fault_modes": "HPC"},
    "FD003": {"conditions": 1, "fault_modes": "HPC + fan"},
    "FD004": {"conditions": 6, "fault_modes": "HPC + fan"},
}
RUL_CAP = 125
WINDOW = 10


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------

def load_subset(data_dir: Union[str, Path], subset: str) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Loads train (with RUL labels), test, and the true RUL of each test engine."""
    data_dir = Path(data_dir)
    train = calculate_rul(load_raw_cmapss_data(data_dir / f"train_{subset}.txt"))
    test = load_raw_cmapss_data(data_dir / f"test_{subset}.txt")
    true_rul = pd.read_csv(data_dir / f"RUL_{subset}.txt", sep=r"\s+", header=None)[0].to_numpy(dtype=float)
    n_test_units = test["unit_id"].nunique()
    if len(true_rul) != n_test_units:
        raise ValueError(f"{subset}: {len(true_rul)} RUL values for {n_test_units} test engines.")
    return train, test, true_rul


# ----------------------------------------------------------------------
# Operating-condition normalisation
# ----------------------------------------------------------------------

def condition_key(df: pd.DataFrame) -> pd.Series:
    """Operating condition from rounded settings (separates the six C-MAPSS conditions exactly)."""
    return df["setting_1"].round().astype(int).astype(str) + "_" + df["setting_3"].round().astype(int).astype(str)


class ConditionNormalizer:
    """Per-operating-condition z-normalisation fitted on training data only."""

    def __init__(self, sensor_columns: Sequence[str]):
        self.sensor_columns = list(sensor_columns)
        self.stats: Dict[str, pd.DataFrame] = {}
        self.condition_ids: Dict[str, int] = {}
        self.centroids: Optional[pd.DataFrame] = None

    def fit(self, train: pd.DataFrame) -> "ConditionNormalizer":
        keys = condition_key(train)
        self.condition_ids = {k: i for i, k in enumerate(sorted(keys.unique()))}
        grouped = train.groupby(keys)[self.sensor_columns]
        self.stats = {"mean": grouped.mean(), "std": grouped.std(ddof=0).replace(0.0, 1.0).fillna(1.0)}
        self.centroids = train.groupby(keys)[["setting_1", "setting_2", "setting_3"]].mean()
        return self

    def _assign(self, df: pd.DataFrame) -> pd.Series:
        keys = condition_key(df)
        unknown = ~keys.isin(self.condition_ids)
        if unknown.any():  # nearest training condition by settings
            pts = df.loc[unknown, ["setting_1", "setting_2", "setting_3"]].to_numpy()
            cents = self.centroids.to_numpy()
            nearest = np.argmin(((pts[:, None, :] - cents[None, :, :]) ** 2).sum(-1), axis=1)
            keys.loc[unknown] = self.centroids.index.to_numpy()[nearest]
        return keys

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.stats:
            raise RuntimeError("ConditionNormalizer must be fitted before transform.")
        out = df.copy()
        keys = self._assign(df)
        mean = self.stats["mean"].loc[keys].to_numpy()
        std = self.stats["std"].loc[keys].to_numpy()
        out[self.sensor_columns] = (df[self.sensor_columns].to_numpy() - mean) / std
        out["condition"] = keys.map(self.condition_ids).astype(int).to_numpy()
        return out


# ----------------------------------------------------------------------
# Features, metrics
# ----------------------------------------------------------------------

def build_features(df: pd.DataFrame, sensors: Sequence[str] = DEFAULT_SENSOR_COLUMNS) -> pd.DataFrame:
    """Causal per-engine features on (normalised) sensors."""
    base = df.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
    out = add_causal_rolling_features(base, list(sensors), window_size=WINDOW)
    out = add_difference_features(out, list(sensors))
    out = add_trend_features(out, list(sensors), window_size=WINDOW)
    return out


def feature_columns(df: pd.DataFrame, sensors: Sequence[str] = DEFAULT_SENSOR_COLUMNS) -> List[str]:
    engineered = [c for c in df.columns if any(c.startswith(f"{s}_") for s in sensors)]
    return ["cycle", "setting_1", "setting_2", "setting_3", "condition"] + list(sensors) + engineered


def phm08_score(true_rul: np.ndarray, pred_rul: np.ndarray) -> float:
    """PHM08 asymmetric score (lower is better; late predictions cost more)."""
    d = np.asarray(pred_rul, dtype=float) - np.asarray(true_rul, dtype=float)
    return float(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0).sum())


def regression_metrics(true_rul: np.ndarray, pred_rul: np.ndarray) -> Dict[str, float]:
    err = np.asarray(pred_rul, dtype=float) - np.asarray(true_rul, dtype=float)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "phm08_score": phm08_score(true_rul, pred_rul),
        "late_predictions_pct": float((err > 0).mean() * 100),
    }


# ----------------------------------------------------------------------
# Benchmark
# ----------------------------------------------------------------------

def evaluate_subset(
    data_dir: Union[str, Path],
    subset: str,
    xgb_params: Optional[Dict] = None,
    condition_normalization: bool = True,
) -> Tuple[List[Dict], pd.DataFrame]:
    """Trains uncapped and capped models on one subset and scores the official test set."""
    train, test, true_rul = load_subset(data_dir, subset)
    sensors = list(DEFAULT_SENSOR_COLUMNS)

    norm = ConditionNormalizer(sensors).fit(train)
    if condition_normalization:
        train_n, test_n = norm.transform(train), norm.transform(test)
    else:  # ablation: raw sensors, condition id still available as a feature
        train_n = train.assign(condition=condition_key(train).map(norm.condition_ids).astype(int))
        test_n = test.assign(condition=norm._assign(test).map(norm.condition_ids).astype(int))
    train_f = build_features(train_n, sensors)
    test_f = build_features(test_n, sensors)
    cols = feature_columns(train_f, sensors)

    last = test_f.sort_values(["unit_id", "cycle"]).groupby("unit_id").tail(1).sort_values("unit_id")
    params = dict(xgb_params or load_xgboost_config(PROJECT_ROOT / "configs" / "config.yaml"))

    rows, preds = [], pd.DataFrame({"subset": subset, "unit_id": last["unit_id"].to_numpy(), "true_rul": true_rul})
    for target_name, y in (("uncapped", train["rul"]), (f"capped_{RUL_CAP}", train["rul"].clip(upper=RUL_CAP))):
        y = train_f[["unit_id", "cycle"]].merge(
            train.assign(target=y)[["unit_id", "cycle", "target"]], on=["unit_id", "cycle"], how="left"
        )["target"]
        model = XGBRegressor(**params).fit(train_f[cols], y)
        pred = np.clip(model.predict(last[cols]), 0, None)
        preds[f"pred_{target_name}"] = pred
        rows.append({
            "subset": subset,
            "conditions": SUBSET_INFO[subset]["conditions"],
            "fault_modes": SUBSET_INFO[subset]["fault_modes"],
            "train_engines": int(train["unit_id"].nunique()),
            "test_engines": int(len(true_rul)),
            "target": target_name,
            "condition_normalization": condition_normalization,
            **regression_metrics(true_rul, pred),
        })
    return rows, preds


def plot_benchmark(results: pd.DataFrame, predictions: pd.DataFrame, figures_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures_dir.mkdir(parents=True, exist_ok=True)
    c1, c2, ink, muted, grid = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
    subsets = list(results["subset"].unique())
    targets = [("uncapped", "Uncapped target", c1), (f"capped_{RUL_CAP}", f"Capped at {RUL_CAP}", c2)]

    # 1. RMSE per subset (grouped bars, one axis)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    width, gap = 0.36, 0.02
    x = np.arange(len(subsets))
    for i, (key, label, color) in enumerate(targets):
        vals = [results[(results.subset == s) & (results.target == key)]["rmse"].iloc[0] for s in subsets]
        pos = x + (i - 0.5) * (width + gap)
        ax.bar(pos, vals, width=width, color=color, label=label)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=9, color=ink)
    ax.set_xticks(x, [f"{s}\n{SUBSET_INFO[s]['conditions']} cond. · {SUBSET_INFO[s]['fault_modes']}" for s in subsets])
    ax.set_ylabel("RMSE on official test set (cycles)", color=muted)
    ax.set_title("RUL error on the official C-MAPSS test sets (lower is better)", loc="left", fontsize=12)
    ax.legend(frameon=False, loc="upper left")
    ax.grid(axis="y", color=grid)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(figures_dir / "subset_rmse.png", dpi=140)
    plt.close(fig)

    # 2. True vs predicted RUL per subset (small multiples, capped model)
    key = f"pred_capped_{RUL_CAP}"
    fig, axes = plt.subplots(1, len(subsets), figsize=(4 * len(subsets), 4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)
    lim = max(predictions["true_rul"].max(), predictions[key].max()) * 1.05
    for ax, s in zip(axes, subsets):
        d = predictions[predictions.subset == s]
        ax.plot([0, lim], [0, lim], color=muted, linestyle="--", linewidth=1)
        ax.scatter(d["true_rul"], d[key], s=14, color=c2, alpha=0.75, linewidths=0)
        ax.set_title(s, loc="left", fontsize=11)
        ax.set_xlabel("True RUL", color=muted)
        ax.grid(color=grid)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel(f"Predicted RUL (capped-{RUL_CAP} model)", color=muted)
    fig.suptitle("Predicted vs true RUL at the last test cycle (dashed line = perfect prediction)",
                 x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "subset_predictions.png", dpi=140)
    plt.close(fig)


def run_subset_benchmark(
    data_dir: Union[str, Path] = DEFAULT_DATA_DIR,
    subsets: Sequence[str] = SUBSETS,
    results_csv: Union[str, Path] = DEFAULT_RESULTS_CSV,
    predictions_csv: Union[str, Path] = DEFAULT_PREDICTIONS_CSV,
    figures_dir: Union[str, Path] = DEFAULT_FIGURES_DIR,
    make_figures: bool = True,
    ablation_csv: Optional[Union[str, Path]] = DEFAULT_ABLATION_CSV,
) -> pd.DataFrame:
    """Runs the benchmark on every requested subset whose files are present."""
    data_dir = Path(data_dir)
    all_rows, all_preds, skipped, ablation_rows = [], [], [], []
    for subset in subsets:
        needed = [data_dir / f"{p}_{subset}.txt" for p in ("train", "test", "RUL")]
        if not all(p.exists() for p in needed):
            skipped.append(subset)
            continue
        print(f"[..] {subset}: training and scoring ...", flush=True)
        rows, preds = evaluate_subset(data_dir, subset)
        all_rows.extend(rows)
        all_preds.append(preds)
        if ablation_csv is not None and SUBSET_INFO[subset]["conditions"] > 1:
            print(f"[..] {subset}: ablation without condition normalisation ...", flush=True)
            ablation_rows.extend(rows)
            ablation_rows.extend(evaluate_subset(data_dir, subset, condition_normalization=False)[0])
    if not all_rows:
        raise SystemExit(
            f"No complete subsets found in {data_dir}. Each subset needs train_FD00x.txt, "
            "test_FD00x.txt and RUL_FD00x.txt from the NASA C-MAPSS download."
        )

    results = pd.DataFrame(all_rows)
    predictions = pd.concat(all_preds, ignore_index=True)
    Path(results_csv).parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(results_csv, index=False)
    predictions.to_csv(predictions_csv, index=False)
    if ablation_rows:
        ablation = pd.DataFrame(ablation_rows)[
            ["subset", "target", "condition_normalization", "rmse", "mae", "phm08_score"]
        ]
        ablation.to_csv(ablation_csv, index=False)
    if make_figures:
        plot_benchmark(results, predictions, Path(figures_dir))

    print("=" * 72)
    print("C-MAPSS OFFICIAL TEST-SET BENCHMARK (RUL at last test cycle)")
    print("=" * 72)
    print(results[["subset", "target", "test_engines", "rmse", "mae", "phm08_score", "late_predictions_pct"]]
          .round(2).to_string(index=False))
    if ablation_rows:
        print("\nAblation (multi-condition subsets): RMSE with / without condition normalisation")
        print(pd.DataFrame(ablation_rows).pivot_table(
            index=["subset", "target"], columns="condition_normalization", values="rmse").round(2).to_string())
    if skipped:
        print(f"Skipped (files missing): {', '.join(skipped)}")
    print(f"[OK] Results: {results_csv}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark RUL models on the official C-MAPSS test sets.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=list(SUBSETS))
    args = parser.parse_args()
    run_subset_benchmark(args.data_dir, args.subsets)


if __name__ == "__main__":
    main()
