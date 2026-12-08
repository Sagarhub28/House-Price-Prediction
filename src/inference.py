import json
import joblib
import pandas as pd
from .config import MODEL_PATH, METADATA_PATH, FEATURES

ALLOWED_LOCATIONS = {"Rural", "Suburb", "City Center"}
ALLOWED_PROPERTY_TYPES = {"House", "Villa", "Apartment"}

def load_artifacts(model_path=MODEL_PATH, metadata_path=METADATA_PATH):
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Trained model not found. Run: python -m src.model_training")
    return joblib.load(model_path), json.loads(metadata_path.read_text())

def validate_input(payload):
    if not isinstance(payload, dict):
        raise ValueError("Input must be a JSON object.")
    missing = [f for f in FEATURES if f not in payload]
    if missing:
        raise ValueError(f"Missing required fields: {missing}")
    for field in ["Area", "Bedrooms", "Bathrooms", "Age"]:
        try:
            value = float(payload[field])
        except (TypeError, ValueError):
            raise ValueError(f"{field} must be numeric.")
        if not value.is_integer():
            if field in ["Bedrooms", "Bathrooms", "Age"]:
                raise ValueError(f"{field} must be a whole number.")
        if value < 0:
            raise ValueError(f"{field} cannot be negative.")
        payload[field] = int(value) if value.is_integer() else value
    if payload["Area"] <= 0:
        raise ValueError("Area must be greater than zero.")
    if not 1 <= payload["Bedrooms"] <= 20:
        raise ValueError("Bedrooms must be between 1 and 20.")
    if not 1 <= payload["Bathrooms"] <= 20:
        raise ValueError("Bathrooms must be between 1 and 20.")
    if payload["Age"] > 200:
        raise ValueError("Age must be 200 years or less.")
    if payload["Location"] not in ALLOWED_LOCATIONS:
        raise ValueError(f"Location must be one of: {sorted(ALLOWED_LOCATIONS)}")
    if payload["Property_Type"] not in ALLOWED_PROPERTY_TYPES:
        raise ValueError(f"Property_Type must be one of: {sorted(ALLOWED_PROPERTY_TYPES)}")
    return {k: payload[k] for k in FEATURES}

def predict(payload, model=None, metadata=None):
    clean = validate_input(dict(payload))
    if model is None or metadata is None:
        model, metadata = load_artifacts()
    X = pd.DataFrame([clean], columns=FEATURES)
    price = float(model.predict(X)[0])
    offsets = metadata.get("residual_interval_90", {})
    lower = max(0.0, price + float(offsets.get("lower_offset", 0)))
    upper = max(lower, price + float(offsets.get("upper_offset", 0)))
    return {"predicted_price": max(0.0, price), "indicative_lower": lower,
            "indicative_upper": upper, "model_version": metadata.get("model_version")}
