"""Loading, validating and generating flight records.

`generate_synthetic` creates a SYNTHETIC dataset for demos and tests. The
risk label comes from a hand-written formula plus noise, so metrics on it
show the pipeline works; they say nothing about real-world aviation risk.
To use real data, pass a CSV with the columns in crashrisk.features to
`load_csv`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import CATEGORY_VALUES, CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET


def generate_synthetic(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "aircraft_age_years": rng.gamma(4, 3, n).clip(0, 45).round(1),
        "pilot_flight_hours": rng.lognormal(8.2, 0.7, n).clip(250, 30000).round(),
        "maintenance_overdue_days": rng.exponential(4, n).round(),
        "wind_speed_kts": rng.gamma(2.5, 6, n).clip(0, 80).round(1),
        "visibility_km": rng.uniform(0.2, 10, n).round(1),
        "precipitation_mm": rng.exponential(1.5, n).round(1),
        "passengers": rng.integers(10, 400, n),
        "flight_phase": rng.choice(CATEGORY_VALUES["flight_phase"], n, p=[.15, .15, .4, .15, .15]),
        "aircraft_type": rng.choice(CATEGORY_VALUES["aircraft_type"], n),
        "time_of_day": rng.choice(CATEGORY_VALUES["time_of_day"], n, p=[.7, .3]),
    })

    phase_risk = df["flight_phase"].map({"takeoff": 1.0, "climb": 0.3, "cruise": -0.8, "descent": 0.3, "landing": 1.2})
    logit = (
        -3.2
        + 0.04 * df["aircraft_age_years"]
        - 0.6 * np.log10(df["pilot_flight_hours"] / 1000 + 0.1)
        + 0.08 * df["maintenance_overdue_days"]
        + 0.045 * df["wind_speed_kts"]
        - 0.25 * df["visibility_km"]
        + 0.15 * df["precipitation_mm"]
        + phase_risk
        + 0.5 * (df["time_of_day"] == "night")
        + rng.normal(0, 0.6, n)
    )
    df[TARGET] = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return df


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return validate(df, require_target=True)


def validate(df: pd.DataFrame, require_target: bool = False) -> pd.DataFrame:
    """Check columns and types, coerce numerics and drop unusable rows."""
    needed = FEATURES + ([TARGET] if require_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    df = df.copy()
    for col in NUMERIC_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        if (df[col] < 0).any():
            raise ValueError(f"Column {col} has negative values")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip().str.lower()
    return df.dropna(subset=[TARGET] if require_target else [])
