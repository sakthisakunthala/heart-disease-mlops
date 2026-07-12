# API Testing Steps

## 1. Start the API

```bash
call venv\Scripts\activate && uvicorn src.heart_disease_model.app:app --host 0.0.0.0 --port 8000
```

## 2. Health Check

```bash
curl http://localhost:8000/health
```

Expected: `{"status":"healthy","model_loaded":true}`

## 3. Predict Endpoint

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_input.json
```

Expected: `{"prediction":0,"confidence":0.59,"risk_label":"Low Risk"}`

## 4. Metrics Endpoint

```bash
curl http://localhost:8000/metrics
```

Returns Prometheus-format metrics including prediction count and latency.

## 5. Swagger UI

Open in browser: http://localhost:8000/docs
