from pydantic import BaseModel, conlist
from typing import List, Dict

# Input schema: exactly 64 pixel values for the 8x8 image
class DigitsData(BaseModel):
    pixels: conlist(int, min_items=64, max_items=64)

# Response for simple prediction
class DigitsResponse(BaseModel):
    prediction: int

# Response for prediction probabilities
class DigitsProbaResponse(BaseModel):
    prediction: int
    probabilities: Dict[int, float]  # e.g., {0: 0.01, 1: 0.95, ...}

# Response for model info
class ModelInfoResponse(BaseModel):
    model_type: str
    dataset: str
    accuracy: float
    n_classes: int
