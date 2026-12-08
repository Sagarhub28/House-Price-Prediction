from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "house_prices.csv"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "house_price_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
RANDOM_STATE = 42
TARGET = "Price"
ID_COLUMN = "Property_ID"
NUMERIC_FEATURES = ["Area", "Bedrooms", "Bathrooms", "Age"]
CATEGORICAL_FEATURES = ["Location", "Property_Type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
