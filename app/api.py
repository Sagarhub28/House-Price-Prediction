import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from src.inference import predict, load_artifacts

app = FastAPI(title="House Price Prediction API", version="1.0.0",
              description="Predict a house price from property characteristics.")
class HouseInput(BaseModel):
    Area: float = Field(gt=0)
    Bedrooms: int = Field(ge=1, le=20)
    Bathrooms: int = Field(ge=1, le=20)
    Age: int = Field(ge=0, le=200)
    Location: str
    Property_Type: str

@app.get("/health")
def health():
    try:
        _, meta = load_artifacts()
        return {"status": "ok", "model_version": meta.get("model_version")}
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Model not trained")

@app.post("/predict")
def predict_price(payload: HouseInput):
    try:
        return predict(payload.model_dump())
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
