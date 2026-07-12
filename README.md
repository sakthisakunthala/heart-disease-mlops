# Heart Disease Prediction - MLOps Pipeline

End-to-end ML pipeline for predicting heart disease risk using the UCI Heart Disease dataset, deployed as a containerized, monitored REST API.

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  Raw Data   │───▶│ Preprocessing│───▶│  Training   │───▶│ Model Store  │
│ (UCI CSV)   │    │  & EDA       │    │  + MLflow   │    │  (pickle)    │
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                                  │
┌─────────────┐    ┌──────────────┐    ┌─────────────┐           │
│  Grafana    │◀───│  Prometheus  │◀───│  FastAPI    │◀──────────┘
│  Dashboard  │    │  Metrics     │    │  /predict   │
└─────────────┘    └──────────────┘    └──────┬──────┘
                                              │
                                    ┌─────────▼─────────┐
                                    │   Docker / K8s    │
                                    └───────────────────┘
```

## Project Structure

```
heart-disease-mlops/
├── .github/workflows/ci.yml       # CI/CD pipeline (lint, test, train, build)
├── src/heart_disease_model/
│   ├── data_processing.py         # Data loading, cleaning & EDA
│   ├── train.py                   # Model training + MLflow tracking
│   └── app.py                     # FastAPI serving + Prometheus metrics
├── tests/test_pipeline.py         # Unit tests (pytest)
├── data/raw/                      # UCI Heart Disease dataset files
├── models/                        # Saved model artifacts
├── notebooks/                     # EDA plots & evaluation charts
├── scripts/
│   ├── download_data.py           # Dataset download script
│   └── generate_plots.py         # Generate evaluation plots
├── k8s/deployment.yaml            # Kubernetes manifests
├── monitoring/prometheus.yml      # Prometheus scrape config
├── screenshots/                   # CI/CD & deployment screenshots
├── docs/                          # Documentation & checklists
├── Dockerfile                     # Container definition
├── docker-compose.yml             # Full stack (API + Prometheus + Grafana)
├── requirements.txt               # Python dependencies (pinned)
├── sample_input.json              # Sample API request
└── README.md
```

## Quick Start

```bash
# 1. Clone & setup
git clone https://github.com/sakthisakunthala/heart-disease-mlops.git
cd heart-disease-mlops
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt

# 2. Run EDA
python -m src.heart_disease_model.data_processing

# 3. Train models
python -m src.heart_disease_model.train

# 4. Run tests
pytest tests/ -v

# 5. Start API
uvicorn src.heart_disease_model.app:app --host 0.0.0.0 --port 8000

# 6. Test prediction
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d @sample_input.json
```

## Dataset

- **Source:** UCI Machine Learning Repository - Heart Disease
- **Samples:** 303 (297 after cleaning)
- **Features:** 13 (age, sex, chest pain type, blood pressure, cholesterol, etc.)
- **Target:** Binary (0 = no disease, 1 = disease present)
- Missing values (`?`) handled by dropping rows
- Target binarized: values 1-4 mapped to 1

## Model Results

| Model | Accuracy | Precision | Recall | ROC-AUC |
|-------|----------|-----------|--------|---------|
| Logistic Regression | 83.3% | 84.6% | 78.6% | **94.9%** |
| Random Forest | 83.3% | 87.5% | 75.0% | 94.4% |

- StandardScaler + Classifier in sklearn Pipeline
- 5-fold cross-validation
- Best model selected by ROC-AUC → saved to `models/best_model.pkl`

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Predict heart disease risk |
| `/metrics` | GET | Prometheus metrics |
| `/docs` | GET | Swagger UI |

**Sample Response:**
```json
{"prediction": 0, "confidence": 0.597, "risk_label": "Low Risk"}
```

## MLflow Experiment Tracking

```bash
mlflow ui
# Open http://localhost:5000
```

Logs: hyperparameters, metrics, CV scores, model artifacts for all runs.

## Docker

```bash
docker build -t heart-disease-api:latest .
docker run -p 8000:8000 heart-disease-api:latest
```

## Full Stack (API + Monitoring)

```bash
docker-compose up --build
```

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (admin/admin)

## Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
kubectl get pods
kubectl get svc heart-disease-api-service
```

2 replicas with health checks, exposed via LoadBalancer on port 80.

## CI/CD Pipeline

GitHub Actions (`.github/workflows/ci.yml`):
1. **Lint** → flake8
2. **Test** → pytest
3. **Train** → model training + artifact upload
4. **Build** → Docker image

## Screenshots

| Docker Running | API Prediction | CI/CD Pipeline |
|:-:|:-:|:-:|
| ![Docker](screenshots/docker_run.png) | ![API](screenshots/api_test.png) | ![CI](screenshots/ci_pipeline.png) |

## Repository

**GitHub:** [https://github.com/sakthisakunthala/heart-disease-mlops](https://github.com/sakthisakunthala/heart-disease-mlops)
