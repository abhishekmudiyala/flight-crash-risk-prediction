"""Train and evaluate crash-risk models.

Usage:
    python -m crashrisk.train                    # synthetic data
    python -m crashrisk.train --data flights.csv # your own CSV
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import generate_synthetic, load_csv
from .features import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES, TARGET

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def build_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([("num", numeric, NUMERIC_FEATURES), ("cat", categorical, CATEGORICAL_FEATURES)])


def candidate_models(seed: int) -> dict:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }


def train(df, seed: int = 42, out_dir: Path = MODEL_DIR) -> dict:
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    results, best_name, best_pipe = {}, None, None
    for name, model in candidate_models(seed).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        results[name] = {
            "accuracy": round(accuracy_score(y_test, pred), 4),
            "f1": round(f1_score(y_test, pred), 4),
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
        }
        print(f"\n== {name} ==\n{classification_report(y_test, pred, digits=3)}ROC AUC: {results[name]['roc_auc']}")
        if best_name is None or results[name]["roc_auc"] > results[best_name]["roc_auc"]:
            best_name, best_pipe = name, pipe

    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, out_dir / "model.joblib")
    meta = {"best_model": best_name, "metrics": results, "n_rows": len(df), "positive_rate": round(float(y.mean()), 4)}
    (out_dir / "metrics.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved {best_name} to {out_dir / 'model.joblib'}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", help="CSV of flight records. Omit to use synthetic data.")
    parser.add_argument("--rows", type=int, default=5000, help="Synthetic rows to generate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    df = load_csv(args.data) if args.data else generate_synthetic(args.rows, args.seed)
    train(df, args.seed)


if __name__ == "__main__":
    main()
