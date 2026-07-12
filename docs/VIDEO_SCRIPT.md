# Video Demonstration Script

## Duration: 5-7 minutes

### 1. Introduction (30s)
- Project overview: Heart Disease Prediction MLOps Pipeline
- Dataset: UCI Heart Disease (303 samples, 13 features)

### 2. EDA & Training (1 min)
- Run `python -m src.heart_disease_model.data_processing`
- Show EDA plots in `notebooks/`
- Run `python -m src.heart_disease_model.train`
- Show model metrics output

### 3. MLflow (1 min)
- Run `mlflow ui`
- Show experiment runs, parameters, metrics

### 4. Testing & CI/CD (1 min)
- Run `pytest tests/ -v` — show all tests passing
- Show GitHub Actions workflow in `.github/workflows/ci.yml`
- Show pipeline run on GitHub (screenshot)

### 5. API Demo (1 min)
- Start API: `uvicorn src.heart_disease_model.app:app --port 8000`
- Show `/health`, `/predict`, `/metrics` endpoints
- Show Swagger UI at `/docs`

### 6. Docker & Kubernetes (1 min)
- Show Dockerfile and docker-compose.yml
- Show `k8s/deployment.yaml`
- Show deployment screenshots

### 7. Monitoring (30s)
- Show Prometheus metrics from `/metrics`
- Show docker-compose with Grafana setup

### 8. Conclusion (30s)
- Recap all 9 tasks completed
- Show repository link
