"""
Features Package (`src.features`)
--------------------------------
Extracts domain-specific features from raw sensor signals.
Includes time-domain metrics (mean, RMS, std, kurtosis), sliding window aggregations,
and causal time-series transformations.
"""

from src.features.engineering import (
    load_rul_dataset,
    add_causal_rolling_features,
    add_difference_features,
    add_trend_features,
    create_engineered_dataset,
    validate_engineered_dataset,
    DEFAULT_SENSOR_COLUMNS,
    EXCLUDED_SENSOR_COLUMNS,
)

__all__ = [
    "load_rul_dataset",
    "add_causal_rolling_features",
    "add_difference_features",
    "add_trend_features",
    "create_engineered_dataset",
    "validate_engineered_dataset",
    "DEFAULT_SENSOR_COLUMNS",
    "EXCLUDED_SENSOR_COLUMNS",
]

