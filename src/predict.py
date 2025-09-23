import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Path to model
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "digits_model.pkl")

# Global variable for model
_model: RandomForestClassifier = None

def load_model():
    """Load the trained RandomForest model from file."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Train the model first.")
        _model = joblib.load(MODEL_PATH)
    return _model

def predict_digit(pixels: list) -> int:
    """Predict a digit (0–9) given 64 pixel values."""
    model = load_model()
    X = np.array(pixels).reshape(1, -1)
    prediction = model.predict(X)[0]
    return int(prediction)

def predict_digit_proba(pixels: list) -> dict:
    """Return prediction and probability distribution for all digits."""
    model = load_model()
    X = np.array(pixels).reshape(1, -1)
    proba = model.predict_proba(X)[0]
    prediction = int(np.argmax(proba))
    # Build dictionary {class: probability}
    probabilities = {i: float(round(p, 4)) for i, p in enumerate(proba)}
    return {"prediction": prediction, "probabilities": probabilities}
