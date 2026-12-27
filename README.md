# Flight Crash-Risk Prediction

A machine learning pipeline that predicts whether a flight is high-risk, from data preparation to model inference, served behind an interactive web frontend.

> **About this repo:** this is a clean rebuild of my academic team project (Aug 2022 – Mar 2023) as a single, runnable reference implementation. It ships with a **synthetic** dataset generator so anyone can run it end to end. Metrics below come from that synthetic data and do not describe real-world aviation risk.

## Features
- **Data preparation:** column validation, type coercion, median/most-frequent imputation, scaling and one-hot encoding in a scikit-learn `Pipeline`
- **Model comparison:** logistic regression vs. random forest, with the best model by ROC AUC saved automatically
- **Inference:** a `RiskModel` class that returns a probability and a low/medium/high band
- **Web app:** Flask JSON API (`POST /api/predict`) plus a form-based frontend
- **Tests:** pytest covering data, training, prediction and the API

## Project structure
```
crashrisk/
  features.py   # feature lists shared by training and inference
  data.py       # load/validate CSVs, generate synthetic data
  train.py      # train, evaluate and save the best model
  predict.py    # load the model and score records
app.py          # Flask API + frontend
templates/, static/
tests/
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m crashrisk.train          # trains on 5,000 synthetic flights
python app.py                      # open http://127.0.0.1:5000
pytest                             # run the tests
```

Train on your own data with `python -m crashrisk.train --data flights.csv`. The CSV needs the columns listed in `crashrisk/features.py` and a 0/1 `high_risk` column.

## API
```bash
curl -X POST http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "aircraft_age_years": 30, "pilot_flight_hours": 600, "maintenance_overdue_days": 20,
  "wind_speed_kts": 45, "visibility_km": 0.5, "precipitation_mm": 8, "passengers": 120,
  "flight_phase": "landing", "aircraft_type": "regional", "time_of_day": "night"}'
# {"risk_band": "high", "risk_probability": 0.998}
```

## Results on synthetic data (5,000 rows, ~9.5% high-risk, 20% test split)
| Model | Accuracy | F1 (high-risk) | ROC AUC |
|---|---|---|---|
| Logistic regression | 0.715 | 0.329 | **0.806** |
| Random forest | 0.852 | 0.388 | 0.796 |

Because high-risk flights are rare, ROC AUC and F1 are more useful than raw accuracy here. Both models use balanced class weights.

## Tech
Python · scikit-learn · Pandas · NumPy · Flask · HTML/CSS/JavaScript · pytest

## Author
Abhishek Reddy Mudiyala · [Portfolio](https://abhishekmudiyala.github.io/abhishek.rm.github.io/) · [LinkedIn](https://www.linkedin.com/in/abhishek-reddy-mudiyala)

