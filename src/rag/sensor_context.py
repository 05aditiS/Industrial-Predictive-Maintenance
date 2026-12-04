"""
Sensor Context for Maintenance Intelligence (`src.rag.sensor_context`)
---------------------------------------------------------------------
Turns a real-time inference result into plain-language maintenance context:

1. A catalog of the C-MAPSS sensor channels (name, subsystem, and the direction
   each channel moves as the engine degrades in FD001).
2. A healthy-baseline builder that stores the mean and standard deviation of each
   sensor's 10-cycle rolling mean over the healthy part of the training engines'
   lives (RUL above a reference, 125 cycles by default).
3. A deviation scorer that compares the current rolling means with that baseline
   and reports which channels are drifting, and whether the drift is in the
   direction expected for degradation.

Boundary: deviations describe how unusual the current readings are relative to
healthy training data. They do not establish physical root cause.

Usage (build the baseline from the leakage-safe training split):
    python -m src.rag.sensor_context
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_BASELINE_PATH = PROJECT_ROOT / "models" / "sensor_baseline.json"
DEFAULT_TRAIN_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_train.csv"

# direction: +1 rises with degradation, -1 falls with degradation, 0 not informative.
# Directions were checked against the sign of each channel's correlation with
# (-RUL) on train_FD001.
SENSOR_CATALOG: Dict[str, Dict[str, object]] = {
    "s_1": {"name": "T2 fan inlet temperature", "subsystem": "inlet", "direction": 0},
    "s_2": {"name": "T24 LPC outlet temperature", "subsystem": "lpc", "direction": 1},
    "s_3": {"name": "T30 HPC outlet temperature", "subsystem": "hpc", "direction": 1},
    "s_4": {"name": "T50 LPT outlet temperature", "subsystem": "turbine", "direction": 1},
    "s_5": {"name": "P2 fan inlet pressure", "subsystem": "inlet", "direction": 0},
    "s_6": {"name": "P15 bypass-duct pressure", "subsystem": "bypass", "direction": 0},
    "s_7": {"name": "P30 HPC outlet pressure", "subsystem": "hpc", "direction": -1},
    "s_8": {"name": "Nf physical fan speed", "subsystem": "speed", "direction": 1},
    "s_9": {"name": "Nc physical core speed", "subsystem": "speed", "direction": 1},
    "s_10": {"name": "epr engine pressure ratio", "subsystem": "inlet", "direction": 0},
    "s_11": {"name": "Ps30 HPC outlet static pressure", "subsystem": "hpc", "direction": 1},
    "s_12": {"name": "phi fuel flow to Ps30 ratio", "subsystem": "hpc", "direction": -1},
    "s_13": {"name": "NRf corrected fan speed", "subsystem": "speed", "direction": 1},
    "s_14": {"name": "NRc corrected core speed", "subsystem": "speed", "direction": 1},
    "s_15": {"name": "BPR bypass ratio", "subsystem": "bypass", "direction": 1},
    "s_16": {"name": "farB burner fuel-air ratio", "subsystem": "combustor", "direction": 0},
    "s_17": {"name": "htBleed bleed enthalpy", "subsystem": "bleed", "direction": 1},
    "s_18": {"name": "Nf_dmd demanded fan speed", "subsystem": "speed", "direction": 0},
    "s_19": {"name": "PCNfR_dmd demanded corrected fan speed", "subsystem": "speed", "direction": 0},
    "s_20": {"name": "W31 HPT coolant bleed", "subsystem": "bleed", "direction": -1},
    "s_21": {"name": "W32 LPT coolant bleed", "subsystem": "bleed", "direction": -1},
}

INFORMATIVE_SENSORS: List[str] = [s for s, m in SENSOR_CATALOG.items() if m["direction"] != 0]


@dataclass
class SensorDeviation:
    """Deviation of one sensor's rolling mean from its healthy baseline."""

    sensor: str
    name: str
    subsystem: str
    current_mean: float
    baseline_mean: float
    z_score: float
    expected_direction: int
    degradation_consistent: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)

    def describe(self) -> str:
        arrow = "above" if self.z_score > 0 else "below"
        note = "consistent with degradation" if self.degradation_consistent else "not the usual degradation direction"
        return (
            f"{self.sensor} ({self.name}) is {abs(self.z_score):.1f} SD {arrow} its healthy baseline "
            f"({note})"
        )


def build_sensor_baseline(
    train_path: Union[str, Path] = DEFAULT_TRAIN_PATH,
    output_path: Union[str, Path] = DEFAULT_BASELINE_PATH,
    healthy_rul_threshold: float = 125.0,
    window_size: int = 10,
) -> Dict[str, object]:
    """
    Computes healthy-baseline statistics of each sensor's rolling mean from the
    training split only (validation engines are never used) and writes them to JSON.
    """
    train_path = Path(train_path)
    output_path = Path(output_path)
    df = pd.read_csv(train_path)
    healthy = df[(df["rul"] > healthy_rul_threshold) & (df["cycle"] >= window_size)]
    if healthy.empty:
        raise ValueError("No healthy rows found to build the sensor baseline.")

    sensors: Dict[str, Dict[str, float]] = {}
    for sensor in INFORMATIVE_SENSORS:
        col = f"{sensor}_mean_{window_size}"
        if col not in healthy.columns:
            continue
        sensors[sensor] = {
            "mean": float(healthy[col].mean()),
            "std": float(healthy[col].std(ddof=1)),
        }

    baseline = {
        "description": (
            "Healthy-baseline mean/std of each sensor's causal rolling mean, computed on "
            "training engines only (rows with RUL above the threshold and a full window)."
        ),
        "source": str(train_path.name),
        "healthy_rul_threshold": healthy_rul_threshold,
        "window_size": window_size,
        "rows_used": int(len(healthy)),
        "engines_used": int(healthy["unit_id"].nunique()),
        "sensors": sensors,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(baseline, indent=2), encoding="utf-8")
    return baseline


def load_sensor_baseline(path: Union[str, Path] = DEFAULT_BASELINE_PATH) -> Optional[Dict[str, object]]:
    """Loads the baseline JSON, or returns None if it has not been built yet."""
    path = Path(path)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def compute_sensor_deviations(
    features: Mapping[str, float],
    baseline: Optional[Mapping[str, object]],
    z_threshold: float = 2.0,
    max_items: int = 6,
) -> List[SensorDeviation]:
    """
    Scores each informative sensor's current rolling mean against the baseline.

    Returns the sensors whose absolute z-score is at least ``z_threshold``,
    sorted by absolute z-score (largest first), capped at ``max_items``.
    """
    if not baseline or not features:
        return []
    window = int(baseline.get("window_size", 10))
    stats = baseline.get("sensors", {})
    deviations: List[SensorDeviation] = []
    for sensor, s in stats.items():
        col = f"{sensor}_mean_{window}"
        if col not in features:
            continue
        std = float(s["std"]) or 1e-9
        current = float(features[col])
        z = (current - float(s["mean"])) / std
        if abs(z) < z_threshold:
            continue
        meta = SENSOR_CATALOG.get(sensor, {"name": sensor, "subsystem": "unknown", "direction": 0})
        direction = int(meta["direction"])
        deviations.append(
            SensorDeviation(
                sensor=sensor,
                name=str(meta["name"]),
                subsystem=str(meta["subsystem"]),
                current_mean=current,
                baseline_mean=float(s["mean"]),
                z_score=float(z),
                expected_direction=direction,
                degradation_consistent=(direction != 0 and (z > 0) == (direction > 0)),
            )
        )
    deviations.sort(key=lambda d: (-abs(d.z_score), d.sensor))
    return deviations[:max_items]


if __name__ == "__main__":
    result = build_sensor_baseline()
    print(
        f"[OK] Sensor baseline written to {DEFAULT_BASELINE_PATH} "
        f"({result['rows_used']:,} healthy rows from {result['engines_used']} training engines, "
        f"{len(result['sensors'])} sensors)."
    )
