# main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import joblib
import numpy as np
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")

app = FastAPI(title="House Price Prediction API")

# Load model at startup
model_artifact = {}
if os.path.exists(MODEL_PATH):
    artifact = joblib.load(MODEL_PATH)
    model_artifact["pipeline"] = artifact["pipeline"]
    model_artifact["feature_names"] = artifact["feature_names"]
    model_artifact["metadata"] = artifact
else:
    print("Warning: model.pkl not found. Run train_model.py first.")

# Input model
class PredictionInput(BaseModel):
    sqft: float = Field(..., gt=0)
    bedrooms: int = Field(..., ge=0)
    bathrooms: int = Field(..., ge=0)
    age: float = Field(..., ge=0)

# Output model
class PredictionOutput(BaseModel):
    prediction: float
    confidence: Optional[float] = None

# Health check
@app.get("/")
def health_check():
    status = "healthy" if "pipeline" in model_artifact else "degraded"
    return {"status": status, "message": "API running"}

# Prediction
@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    if "pipeline" not in model_artifact:
        raise HTTPException(status_code=503, detail="Model not loaded")
    try:
        features = np.array([[input_data.sqft, input_data.bedrooms, input_data.bathrooms, input_data.age]])
        pred = float(model_artifact["pipeline"].predict(features)[0])
        return PredictionOutput(prediction=pred)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Model info
@app.get("/model-info")
def model_info():
    if "metadata" not in model_artifact:
        return {"model_loaded": False}
    meta = model_artifact["metadata"]
    return {
        "model_loaded": True,
        "model_type": meta["model_type"],
        "problem_type": meta["problem_type"],
        "features": meta["feature_names"],
        "trained_at": meta["trained_at"],
        "metrics": meta["metrics"]
    }
