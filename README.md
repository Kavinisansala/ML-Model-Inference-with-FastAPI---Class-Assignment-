# House Price Prediction – FastAPI

A minimal FastAPI service that serves a regression model to predict house prices from:
- `sqft` (square footage)
- `bedrooms`
- `bathrooms`
- `age`

## Tech Stack
- FastAPI, Uvicorn
- scikit-learn (LinearRegression in a Pipeline)
- joblib for model serialization

## How it Works
1. `train_model.py` generates a synthetic dataset, trains a model, evaluates it, and saves `model.pkl`.
2. `main.py` loads `model.pkl` on startup and exposes:
   - `GET /` – health check
   - `POST /predict` – single inference
   - `GET /model-info` – model metadata and metrics

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train_model.py          # creates model.pkl
uvicorn main:app --reload
# open http://localhost:8000/docs
