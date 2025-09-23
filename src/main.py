from fastapi import FastAPI, HTTPException
from typing import Dict
import numpy as np
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score

# Import from local modules
from src.schemas import (
    DigitsData,
    DigitsResponse,
    DigitsProbaResponse,
    ModelInfoResponse,
)
from src.predict import predict_digit, predict_digit_proba, load_model

# ------------------------------
# FastAPI app
# ------------------------------
app = FastAPI(
    title="Digits Classifier API",
    description="Predict handwritten digits (0-9) using RandomForest on sklearn Digits dataset.",
    version="1.0.0",
)

# ------------------------------
# Endpoints
# ------------------------------

@app.get("/health")
def health_check() -> Dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}

@app.get("/model_info", response_model=ModelInfoResponse)
def model_info():
    """Return model and dataset information."""
    try:
        model = load_model()
        digits = load_digits()
        X, y = digits.data, digits.target
        y_pred = model.predict(X)
        acc = accuracy_score(y, y_pred)

        return ModelInfoResponse(
            model_type=type(model).__name__,
            dataset="sklearn Digits (8x8 pixel images)",
            accuracy=round(float(acc), 4),
            n_classes=len(np.unique(y)),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict", response_model=DigitsResponse)
def predict(data: DigitsData):
    """Predict a single digit given 64 pixel values."""
    try:
        pred = predict_digit(data.pixels)
        return DigitsResponse(prediction=pred)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict_proba", response_model=DigitsProbaResponse)
def predict_proba(data: DigitsData):
    """Predict digit and return probabilities for all classes."""
    try:
        result = predict_digit_proba(data.pixels)
        return DigitsProbaResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
