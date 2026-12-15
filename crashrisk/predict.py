"""Load a trained model and score flight records."""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .data import validate
from .features import FEATURES
from .train import MODEL_DIR


def risk_band(p: float) -> str:
    if p >= 0.6:
        return "high"
    if p >= 0.3:
        return "medium"
    return "low"


class RiskModel:
    def __init__(self, path: Path = MODEL_DIR / "model.joblib"):
        if not Path(path).exists():
            raise FileNotFoundError(f"No model at {path}. Run `python -m crashrisk.train` first.")
        self.pipeline = joblib.load(path)

    def predict(self, records: list[dict]) -> list[dict]:
        df = validate(pd.DataFrame(records))[FEATURES]
        probs = self.pipeline.predict_proba(df)[:, 1]
        return [{"risk_probability": round(float(p), 4), "risk_band": risk_band(p)} for p in probs]
