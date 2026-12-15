import json

import pandas as pd
import pytest

from crashrisk.data import generate_synthetic, validate
from crashrisk.features import FEATURES, TARGET
from crashrisk.predict import RiskModel, risk_band
from crashrisk.train import train


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    out = tmp_path_factory.mktemp("models")
    meta = train(generate_synthetic(1500, seed=1), seed=1, out_dir=out)
    return out, meta


def test_synthetic_has_all_columns():
    df = generate_synthetic(100)
    assert set(FEATURES + [TARGET]) <= set(df.columns)
    assert df[TARGET].isin([0, 1]).all()


def test_validate_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing columns"):
        validate(pd.DataFrame({"aircraft_age_years": [1]}))


def test_training_beats_chance(trained):
    _, meta = trained
    assert meta["metrics"][meta["best_model"]]["roc_auc"] > 0.7


def test_predict_returns_probability_and_band(trained):
    out, _ = trained
    model = RiskModel(out / "model.joblib")
    record = generate_synthetic(1).drop(columns=[TARGET]).iloc[0].to_dict()
    [res] = model.predict([record])
    assert 0 <= res["risk_probability"] <= 1
    assert res["risk_band"] == risk_band(res["risk_probability"])


def test_api(trained, monkeypatch):
    import app as app_module

    out, _ = trained
    monkeypatch.setattr(app_module, "_model", RiskModel(out / "model.joblib"))
    client = app_module.app.test_client()
    record = generate_synthetic(1).drop(columns=[TARGET]).iloc[0].to_dict()
    record = json.loads(pd.Series(record).to_json())
    resp = client.post("/api/predict", json=record)
    assert resp.status_code == 200
    assert "risk_probability" in resp.get_json()
    assert client.post("/api/predict", json={"bad": 1}).status_code == 400
