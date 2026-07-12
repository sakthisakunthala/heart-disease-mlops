"""FastAPI model serving with monitoring."""
import logging
import time
import joblib
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

MODEL_PATH = Path(__file__).parent.parent.parent / "models" / "best_model.pkl"
model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

app = FastAPI(title="Heart Disease Prediction API", version="1.0.0")

# Prometheus metrics
REQUEST_COUNT = Counter("prediction_requests_total", "Total prediction requests")
REQUEST_LATENCY = Histogram("prediction_latency_seconds", "Prediction latency")
POSITIVE_PREDICTIONS = Counter("positive_predictions_total", "Positive predictions")

FEATURE_NAMES = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]


class PredictionInput(BaseModel):
    age: float
    sex: float
    cp: float
    trestbps: float
    chol: float
    fbs: float
    restecg: float
    thalach: float
    exang: float
    oldpeak: float
    slope: float
    ca: float
    thal: float


class PredictionOutput(BaseModel):
    prediction: int
    confidence: float
    risk_label: str


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    REQUEST_COUNT.inc()
    start = time.time()

    features = np.array([[getattr(input_data, f) for f in FEATURE_NAMES]])
    prediction = int(model.predict(features)[0])
    confidence = float(model.predict_proba(features)[0][prediction])

    latency = time.time() - start
    REQUEST_LATENCY.observe(latency)

    if prediction == 1:
        POSITIVE_PREDICTIONS.inc()

    risk_label = "High Risk" if prediction == 1 else "Low Risk"
    logger.info(f"Prediction: {risk_label}, Confidence: {confidence:.3f}, Latency: {latency:.4f}s")

    return PredictionOutput(
        prediction=prediction, confidence=confidence, risk_label=risk_label
    )


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
