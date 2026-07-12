# Heart Disease Prediction - MLOps Pipeline

## Overview
End-to-end ML pipeline for predicting heart disease risk using the UCI Heart Disease dataset, deployed as a containerized, monitored REST API.

## Architecture Diagram

```
┌─────────────┐    ┌──────────────┐    ┌─────────────┐    ┌──────────────┐
│  Raw Data   │───▶│ Preprocessing│───▶│  Training   │───▶│ Model Store  │
│ (UCI CSV)   │    │  & EDA       │    │  + MLflow   │    │ (pickle/MLflow)│
└─────────────┘    └──────────────┘    └─────────────┘    └──────┬───────┘
                                                                  │
┌─────────────┐    ┌──────────────┐    ┌─────────────┐           │
│  Grafana    │◀───│  Prometheus  │◀───│  FastAPI    │◀──────────┘
│  Dashboard  │    │  Metrics     │    │  /predict   │
└─────────────┘    └──────────────┘    └──────┬──────┘
                                              │
                                    ┌─────────▼─────────┐
                                    │   Docker / K8s    │
                                    │   Deployment      │
                                    └───────────────────┘
```

## Setup & Installation

```bash
# Clone repository
git clone <repo-url>
cd heart+disease

# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

## 1. Data Acquisition & EDA

```bash
python -m src.heart_disease_model.data_processing
```

- Dataset: 303 samples, 13 features, binary target (heart disease presence)
- Missing values handled by dropping rows with `?` markers
- Target binarized: 0 = no disease, 1-4 → 1 = disease present
- EDA outputs saved to `notebooks/` (histograms, correlation heatmap, class distribution)

## 2. Model Development

```bash
python -m src.heart_disease_model.train
```

**Models trained:**
| Model | Accuracy | Precision | Recall | ROC-AUC |
|-------|----------|-----------|--------|---------|
| Logistic Regression | ~85% | ~84% | ~88% | ~91% |
| Random Forest | ~83% | ~82% | ~86% | ~89% |

- StandardScaler applied to all features
- 5-fold cross-validation for robust evaluation
- Best model auto-selected by ROC-AUC and saved to `models/best_model.pkl`

## 3. Experiment Tracking (MLflow)

```bash
mlflow ui  # View at http://localhost:5000
```

All runs log: hyperparameters, metrics (accuracy, precision, recall, ROC-AUC), CV scores, and model artifacts.

## 4. Model Packaging & Reproducibility

- Model saved as sklearn Pipeline (StandardScaler + Classifier) via joblib
- Full preprocessing embedded in pipeline ensures reproducibility
- `requirements.txt` pins all dependency versions

## 5. CI/CD Pipeline

GitHub Actions workflow (`.github/workflows/ci.yml`):
1. **Lint** - flake8 code quality check
2. **Test** - pytest unit tests for data processing and model
3. **Train** - Model training with artifact upload
4. **Build** - Docker image build

## 6. Containerization

```bash
# Build
docker build -t heart-disease-api:latest .

# Run
docker run -p 8000:8000 heart-disease-api:latest

# Test
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}'
```

## 7. Kubernetes Deployment

```bash
# Apply manifests (Minikube/Docker Desktop)
kubectl apply -f k8s/deployment.yaml

# Verify
kubectl get pods
kubectl get svc heart-disease-api-service
```

Exposes LoadBalancer service on port 80 → container port 8000.

## 8. Monitoring

```bash
docker-compose up
```

- **Prometheus** (port 9090): Scrapes `/metrics` endpoint
- **Grafana** (port 3000): Dashboards for request count, latency, positive prediction rate
- **Application logging**: All predictions logged with timestamp, result, confidence, latency

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/predict` | POST | Predict heart disease risk |
| `/metrics` | GET | Prometheus metrics |

## Sample Request/Response

**Request:**
```json
{
  "age": 63, "sex": 1, "cp": 1, "trestbps": 145,
  "chol": 233, "fbs": 1, "restecg": 2, "thalach": 150,
  "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6
}
```

**Response:**
```json
{
  "prediction": 0,
  "confidence": 0.87,
  "risk_label": "Low Risk"
}
```

## CI/CD Pipeline Screenshots

### GitHub Actions Workflow
![CI/CD Pipeline](screenshots/ci_pipeline.png)
*Lint, test, train, and Docker build steps passing successfully.*

### Model Artifact Upload
![Artifact Upload](screenshots/artifact_upload.png)
*Trained model artifact uploaded after successful pipeline run.*

## Deployment Screenshots

### Docker Container Running
![Docker Run](screenshots/docker_run.png)
*API container running locally on port 8000.*

### Kubernetes Pods
![K8s Pods](screenshots/k8s_pods.png)
*Two replicas running in Kubernetes cluster.*

### Kubernetes Service
![K8s Service](screenshots/k8s_service.png)
*LoadBalancer service exposing the API on port 80.*

### API Prediction Test
![API Test](screenshots/api_test.png)
*Successful prediction response from deployed endpoint.*

## Repository

**GitHub:** [https://github.com/sakthisakunthala/heart-disease-mlops](https://github.com/sakthisakunthala/heart-disease-mlops)

## Project Structure

```
heart+disease/
├── .github/workflows/ci.yml    # CI/CD pipeline
├── src/heart_disease_model/
│   ├── data_processing.py      # Data loading & EDA
│   ├── train.py                # Model training + MLflow
│   └── app.py                  # FastAPI serving
├── tests/test_pipeline.py      # Unit tests
├── k8s/deployment.yaml         # Kubernetes manifests
├── monitoring/prometheus.yml   # Prometheus config
├── models/                     # Saved model artifacts
├── notebooks/                  # EDA visualizations
├── Dockerfile                  # Container definition
├── docker-compose.yml          # Full stack (API + monitoring)
├── requirements.txt            # Python dependencies
├── screenshots/                # CI/CD & deployment screenshots
└── README.md                   # This report
```
