"""Flask app: interactive form plus a JSON API for crash-risk predictions.

Run:  python app.py   then open http://127.0.0.1:5000
"""
from flask import Flask, jsonify, render_template, request

from crashrisk.features import CATEGORY_VALUES
from crashrisk.predict import RiskModel

app = Flask(__name__)
_model = None


def model() -> RiskModel:
    global _model
    if _model is None:
        _model = RiskModel()
    return _model


@app.get("/")
def index():
    return render_template("index.html", categories=CATEGORY_VALUES)


@app.post("/api/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify(error="Send a JSON object or a list of objects"), 400
    records = payload if isinstance(payload, list) else [payload]
    try:
        results = model().predict(records)
    except (ValueError, FileNotFoundError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(results if isinstance(payload, list) else results[0])


if __name__ == "__main__":
    app.run(debug=True)
