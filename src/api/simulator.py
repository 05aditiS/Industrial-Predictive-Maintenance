"""
Fleet Telemetry Replay Simulator (`src.api.simulator`)
------------------------------------------------------
Replays raw C-MAPSS telemetry cycle-by-cycle through the same thread-safe
`EngineManager.ingest` path used by `POST /api/v1/telemetry`, so the dashboard
can show a live-looking fleet without an external data feed.

Invariants:
* Only the 26 raw columns are sent (unit_id, cycle, 3 settings, 21 sensors).
  Ground-truth RUL is never read or forwarded.
* By default the simulator replays the validation engines from the leakage-safe
  split (engines never seen during training). If the split file is missing it
  falls back to the lowest unit IDs in the raw file.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from src.api.state import EngineManager
from src.data.make_dataset import load_raw_cmapss_data
from src.inference.realtime_engine import REQUIRED_RAW_COLUMNS

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPLAY_PATH = PROJECT_ROOT / "data" / "raw" / "CMAPSS" / "train_FD001.txt"
DEFAULT_VAL_SPLIT_PATH = PROJECT_ROOT / "data" / "processed" / "CMAPSS" / "train_engineered_val.csv"


class SimulatorUnavailable(RuntimeError):
    """Raised when the replay dataset cannot be loaded."""


class FleetReplaySimulator:
    """Steps a set of engines through recorded telemetry."""

    def __init__(
        self,
        manager: EngineManager,
        dataset_path: Optional[Path] = None,
        val_split_path: Optional[Path] = None,
    ):
        self.manager = manager
        self.dataset_path = Path(
            dataset_path or os.getenv("SIM_DATASET_PATH") or DEFAULT_REPLAY_PATH
        )
        self.val_split_path = Path(val_split_path or DEFAULT_VAL_SPLIT_PATH)
        self._lock = threading.Lock()
        self._df: Optional[pd.DataFrame] = None
        self._streams: Dict[int, pd.DataFrame] = {}
        self._positions: Dict[int, int] = {}
        self.source: str = "none"

    # ------------------------------------------------------------------
    def _load(self) -> pd.DataFrame:
        if self._df is None:
            if not self.dataset_path.exists():
                raise SimulatorUnavailable(
                    f"Replay dataset not found at {self.dataset_path}. Place NASA C-MAPSS "
                    "train_FD001.txt in data/raw/CMAPSS/ or set SIM_DATASET_PATH."
                )
            df = load_raw_cmapss_data(self.dataset_path)
            self._df = df[REQUIRED_RAW_COLUMNS].sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        return self._df

    def available_units(self) -> List[int]:
        return sorted(int(u) for u in self._load()["unit_id"].unique())

    def default_units(self, num_units: int) -> List[int]:
        available = set(self.available_units())
        if self.val_split_path.exists():
            val_units = pd.read_csv(self.val_split_path, usecols=["unit_id"])["unit_id"].unique()
            units = sorted(int(u) for u in val_units if int(u) in available)
            if units:
                self.source = "validation engines (unseen during training)"
                return units[:num_units]
        self.source = "first engines in replay file"
        return sorted(available)[:num_units]

    # ------------------------------------------------------------------
    def start(self, unit_ids: Optional[Sequence[int]] = None, num_units: int = 6) -> Dict[str, Any]:
        """Selects engines to replay and resets their streaming state."""
        with self._lock:
            df = self._load()
            if unit_ids:
                available = set(self.available_units())
                missing = sorted(set(int(u) for u in unit_ids) - available)
                if missing:
                    raise ValueError(f"Unknown unit_id(s) in replay dataset: {missing}")
                units = sorted(set(int(u) for u in unit_ids))
                self.source = "user-selected engines"
            else:
                units = self.default_units(int(num_units))

            for old in list(self._streams):
                self.manager.reset_engine(old)
            self._streams = {u: df[df["unit_id"] == u].reset_index(drop=True) for u in units}
            self._positions = {u: 0 for u in units}
            for u in units:
                self.manager.reset_engine(u)
        return self.status()

    def step(self, cycles: int = 1) -> Dict[str, Any]:
        """Feeds the next ``cycles`` rows of every unfinished engine."""
        if not self._streams:
            raise ValueError("Simulation not started. Call start() first.")
        ingested = 0
        latest: Dict[int, Dict[str, Any]] = {}
        with self._lock:
            for _ in range(max(1, int(cycles))):
                progressed = False
                for unit_id, stream in self._streams.items():
                    pos = self._positions[unit_id]
                    if pos >= len(stream):
                        continue
                    obs = stream.iloc[pos].to_dict()
                    obs["unit_id"] = int(obs["unit_id"])
                    obs["cycle"] = int(obs["cycle"])
                    result = self.manager.ingest(obs)
                    latest[unit_id] = result.to_dict(include_features=False)
                    self._positions[unit_id] = pos + 1
                    ingested += 1
                    progressed = True
                if not progressed:
                    break
        status = self.status()
        status["ingested"] = ingested
        status["latest"] = [latest[u] for u in sorted(latest)]
        return status

    def status(self) -> Dict[str, Any]:
        # The stream length is deliberately not reported: in run-to-failure files the
        # last row is the failure cycle, so exposing it would leak the true RUL.
        engines = [
            {
                "unit_id": u,
                "cycles_replayed": self._positions[u],
                "finished": self._positions[u] >= len(s),
            }
            for u, s in sorted(self._streams.items())
        ]
        return {
            "running": bool(engines) and not all(e["finished"] for e in engines),
            "dataset": self.dataset_path.name,
            "source": self.source,
            "engines": engines,
        }
