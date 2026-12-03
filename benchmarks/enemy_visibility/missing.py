"""Missingness simulation for the rotation policy (W2/RQ2).

Live radar/HUD data cannot provide some training features:

- ``team_health_mean``: radar dots carry no health; the HUD has health bars but
  they are not parsed yet, so the live value is always imputed.
- ``enemy_alive_count`` and its derived features: available from the top HUD
  only when the read is confident and the resolution is calibrated.
- ``ct_alive_count``: unavailable when teammate radar dots are missing and the
  HUD count is not available.

Instead of deleting these features, the policy keeps them and adds explicit
``*_missing`` indicators. Training simulates the live missingness so the model
learns both the observed and the imputed branch; evaluation reports the
complete-observation and live-missing conditions separately.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# A missing group is removed together: derived features are not partially
# observable when their source is missing.
MISSING_GROUPS = {
    "team_health": ["team_health_mean"],
    "enemy_alive": [
        "enemy_alive_count",
        "enemy_unknown_count",
        "enemy_visible_ratio",
    ],
    "ct_alive": ["ct_alive_count"],
}

INDICATORS = {
    "team_health": "team_health_missing",
    "enemy_alive": "enemy_alive_missing",
    "ct_alive": "ct_alive_missing",
}

DEFAULT_TRAIN_RATES = {
    "team_health": 0.5,
    "enemy_alive": 0.3,
    "ct_alive": 0.1,
}

DEFAULT_LIVE_RATES = {
    "team_health": 1.0,
    "enemy_alive": 0.3,
    "ct_alive": 0.1,
}


def add_missing_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for indicator in INDICATORS.values():
        out[indicator] = 0
    return out


def missing_medians(df: pd.DataFrame, columns: list[str]) -> dict[str, float]:
    """Medians from complete data, used for training and live imputation."""
    medians: dict[str, float] = {}
    for column in columns:
        if column not in df.columns:
            continue
        series = pd.to_numeric(df[column], errors="coerce")
        value = float(series.median())
        medians[column] = 0.0 if np.isnan(value) else value
    return medians


def simulate_missing(
    df: pd.DataFrame,
    rates: dict[str, float],
    *,
    seed: int,
) -> pd.DataFrame:
    """Set a random subset of each group to NaN and flag it in the indicator."""
    out = df.copy()
    rng = np.random.default_rng(seed)
    for group, columns in MISSING_GROUPS.items():
        rate = float(rates.get(group, 0.0))
        if rate <= 0.0:
            continue
        mask = rng.random(len(out)) < rate
        if not mask.any():
            continue
        out.loc[mask, INDICATORS[group]] = 1
        for column in columns:
            if column in out.columns:
                out.loc[mask, column] = np.nan
    return out


def impute_numeric(df: pd.DataFrame, medians: dict[str, float]) -> pd.DataFrame:
    out = df.copy()
    for column, median in medians.items():
        if column in out.columns:
            out[column] = pd.to_numeric(out[column], errors="coerce").fillna(median)
    return out
