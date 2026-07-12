"""Generate DOCX report for MLOps Assignment."""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from pathlib import Path
import os

doc = Document()
style = doc.styles['Normal']
style.font.name = 'Calibri'
style.font.size = Pt(11)

BASE = Path(__file__).parent.parent
NOTEBOOKS = BASE / "notebooks"
SCREENSHOTS = BASE / "screenshots"


def add_heading(text, level=1):
    doc.add_heading(text, level=level)


def add_para(text, bold=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = bold
    return p


def add_code(text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Consolas'
    run.font.size = Pt(9)
    return p


def add_image(path, width=5.5):
    if Path(path).exists():
        doc.add_picture(str(path), width=Inches(width))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_table(headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Light Grid Accent 1'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
    for row in rows:
        row_cells = table.add_row().cells
        for i, val in enumerate(row):
            row_cells[i].text = str(val)
    doc.add_paragraph()


# === TITLE PAGE ===
doc.add_paragraph()
doc.add_paragraph()
title = doc.add_heading('MLOps Assignment 01', level=0)
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle = doc.add_heading('Heart Disease Prediction - End-to-End MLOps Pipeline', level=1)
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph()
doc.add_paragraph()

info = [
    ("Course:", "AIMLCZG523 - Machine Learning Operations"),
    ("Student:", "Sakthi Sakunthala"),
    ("Roll Number:", "2024ac05633"),
    ("Date:", "July 2026"),
    ("Repository:", "https://github.com/sakthisakunthala/heart-disease-mlops"),
]
for label, value in info:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"{label} ")
    run.bold = True
    p.add_run(value)

doc.add_page_break()

# === 1. PROJECT OVERVIEW ===
add_heading("1. Project Overview")
add_para("This project implements an end-to-end MLOps pipeline for predicting heart disease risk using the UCI Heart Disease dataset. The solution covers data acquisition, EDA, model training with experiment tracking, CI/CD automation, Docker containerization, Kubernetes deployment, and monitoring.")

add_heading("Problem Statement", level=2)
add_para("Build a machine learning classifier to predict the risk of heart disease based on patient health data, and deploy the solution as a cloud-ready, monitored API.")

add_heading("Dataset", level=2)
add_table(
    ["Property", "Value"],
    [
        ["Source", "UCI Machine Learning Repository"],
        ["Samples", "303 (297 after cleaning)"],
        ["Features", "13 clinical attributes"],
        ["Target", "Binary (0=No Disease, 1=Disease)"],
    ]
)

add_heading("Architecture Diagram", level=2)
add_code("Raw Data -> Preprocessing & EDA -> Training + MLflow -> Model Store (pickle)")
add_code("Model Store -> FastAPI /predict -> Prometheus Metrics -> Grafana Dashboard")
add_code("FastAPI -> Docker Container -> Kubernetes (2 replicas, LoadBalancer)")

add_heading("Technology Stack", level=2)
add_table(
    ["Component", "Technology"],
    [
        ["Language", "Python 3.11"],
        ["ML Framework", "scikit-learn"],
        ["API Framework", "FastAPI"],
        ["Experiment Tracking", "MLflow"],
        ["Containerization", "Docker"],
        ["Orchestration", "Kubernetes"],
        ["CI/CD", "GitHub Actions"],
        ["Monitoring", "Prometheus + Grafana"],
        ["Testing", "Pytest + flake8"],
    ]
)

doc.add_page_break()

# === 2. DATA ACQUISITION & EDA ===
add_heading("2. Data Acquisition & EDA")

add_heading("Data Loading & Cleaning", level=2)
add_para("The dataset is loaded from data/raw/processed.cleveland.data with the following steps:")
add_para("- Missing values marked as '?' are identified and rows dropped (303 -> 297 samples)")
add_para("- Target variable binarized: original values 1-4 mapped to 1 (disease present)")
add_para("- 13 features retained: age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal")

add_heading("Code", level=2)
add_code('df = pd.read_csv(path, header=None, names=COLUMNS, na_values="?")')
add_code('df.dropna(inplace=True)')
add_code('df["target"] = (df["target"] > 0).astype(int)')

add_heading("Dataset Statistics", level=2)
add_table(
    ["Feature", "Mean", "Std", "Min", "Max"],
    [
        ["age", "54.5", "9.0", "29", "77"],
        ["trestbps", "131.7", "17.6", "94", "200"],
        ["chol", "247.4", "52.0", "126", "564"],
        ["thalach", "149.6", "22.9", "71", "202"],
        ["oldpeak", "1.06", "1.17", "0", "6.2"],
    ]
)

add_heading("EDA Visualizations", level=2)

add_para("Class Distribution:", bold=True)
add_para("The dataset is relatively balanced: 160 (54%) no disease, 137 (46%) disease present.")
add_image(NOTEBOOKS / "class_distribution.png", 4.5)

add_para("Correlation Heatmap:", bold=True)
add_para("Key correlations: cp, thalach, exang, oldpeak show strong correlation with target.")
add_image(NOTEBOOKS / "correlation_heatmap.png", 5.0)

add_para("Age Distribution:", bold=True)
add_para("Heart disease is more prevalent in the 55-65 age group.")
add_image(NOTEBOOKS / "age_distribution.png", 4.5)

add_para("Feature Histograms:", bold=True)
add_image(NOTEBOOKS / "feature_histograms.png", 5.5)

doc.add_page_break()

# === 3. FEATURE ENGINEERING & MODEL DEVELOPMENT ===
add_heading("3. Feature Engineering & Model Development")

add_heading("Feature Preparation", level=2)
add_para("- StandardScaler applied to normalize all 13 features")
add_para("- sklearn Pipeline ensures preprocessing is coupled with the model")
add_code('Pipeline([("scaler", StandardScaler()), ("model", model)])')

add_heading("Models Trained", level=2)
add_para("1. Logistic Regression (max_iter=1000, random_state=42)")
add_para("2. Random Forest Classifier (n_estimators=100, max_depth=5, random_state=42)")

add_heading("Evaluation Results", level=2)
add_table(
    ["Model", "Accuracy", "Precision", "Recall", "ROC-AUC"],
    [
        ["Logistic Regression", "83.3%", "84.6%", "78.6%", "94.9%"],
        ["Random Forest", "83.3%", "87.5%", "75.0%", "94.4%"],
    ]
)

add_heading("Cross-Validation (5-Fold)", level=2)
add_table(
    ["Model", "CV ROC-AUC Mean", "CV ROC-AUC Std"],
    [
        ["Logistic Regression", "0.8753", "0.0876"],
        ["Random Forest", "0.8966", "0.0583"],
    ]
)

add_heading("Model Selection", level=2)
add_para("Best Model: Logistic Regression (ROC-AUC = 0.9498)", bold=True)
add_para("Rationale: Highest test ROC-AUC, better recall (important for medical diagnosis), simpler and more interpretable.")

add_heading("Confusion Matrices", level=2)
add_image(NOTEBOOKS / "logistic_regression_confusion_matrix.png", 3.5)
add_image(NOTEBOOKS / "random_forest_confusion_matrix.png", 3.5)

add_heading("ROC Curves", level=2)
add_image(NOTEBOOKS / "logistic_regression_roc_curve.png", 3.5)
add_image(NOTEBOOKS / "random_forest_roc_curve.png", 3.5)

doc.add_page_break()

# === 4. EXPERIMENT TRACKING ===
add_heading("4. Experiment Tracking with MLflow")

add_heading("Integration", level=2)
add_code('mlflow.set_experiment("heart-disease-classification")')
add_code('with mlflow.start_run(run_name=model_name):')
add_code('    mlflow.log_params(model.get_params())')
add_code('    mlflow.log_metrics(metrics)')
add_code('    mlflow.sklearn.log_model(pipeline, model_name)')

add_heading("What is Logged", level=2)
add_table(
    ["Category", "Items"],
    [
        ["Parameters", "All model hyperparameters"],
        ["Metrics", "accuracy, precision, recall, roc_auc, cv_roc_auc_mean/std"],
        ["Artifacts", "Trained sklearn pipeline model"],
        ["Run Info", "Run name, timestamp, duration"],
    ]
)

add_heading("MLflow UI Access", level=2)
add_code("mlflow ui --host 127.0.0.1 --port 5000")
add_para("Open http://localhost:5000 to view all experiment runs, compare models, and download artifacts.")

doc.add_page_break()

# === 5. MODEL PACKAGING ===
add_heading("5. Model Packaging & Reproducibility")

add_heading("Model Serialization", level=2)
add_para("The best model is saved as a complete sklearn Pipeline (scaler + classifier):")
add_code('joblib.dump(best_pipeline, "models/best_model.pkl")')

add_heading("Reproducibility Guarantees", level=2)
add_para("1. Pinned Dependencies (requirements.txt) - all versions locked")
add_para("2. Pipeline Architecture - StandardScaler embedded in Pipeline")
add_para("3. Random Seeds - all models use random_state=42")
add_para("4. Data Download Script (scripts/download_data.py) - automated acquisition")

add_heading("Requirements", level=2)
add_code("pandas==2.1.4")
add_code("numpy==1.26.2")
add_code("scikit-learn==1.3.2")
add_code("mlflow==2.9.2")
add_code("fastapi==0.104.1")
add_code("prometheus-client==0.19.0")

doc.add_page_break()

# === 6. CI/CD ===
add_heading("6. CI/CD Pipeline & Automated Testing")

add_heading("Unit Tests (8 test cases)", level=2)
add_table(
    ["Test", "Purpose"],
    [
        ["test_load_data_shape", "Verify 14 columns, >200 rows"],
        ["test_no_missing_values", "Confirm no NaN after cleaning"],
        ["test_binary_target", "Target is only 0 or 1"],
        ["test_feature_target_split", "X/y split correctness"],
        ["test_column_names", "Column names match expected"],
        ["test_model_prediction_shape", "Output shape is (1,)"],
        ["test_model_prediction_values", "Prediction is 0 or 1"],
        ["test_model_proba", "Probabilities sum to 1.0"],
    ]
)
add_para("Result: All 8 tests passing.", bold=True)

add_heading("GitHub Actions Pipeline", level=2)
add_table(
    ["Stage", "Tool", "Purpose"],
    [
        ["Lint", "flake8", "Code quality & style"],
        ["Test", "pytest", "Unit test validation"],
        ["Train", "python", "Model training"],
        ["Artifact", "upload-artifact", "Save model.pkl"],
        ["Build", "docker build", "Container image"],
    ]
)

add_heading("CI/CD Screenshot", level=2)
add_image(SCREENSHOTS / "ci_pipeline.png", 5.5)

doc.add_page_break()

# === 7. CONTAINERIZATION ===
add_heading("7. Model Containerization")

add_heading("Dockerfile", level=2)
add_code("FROM python:3.11-slim")
add_code("WORKDIR /app")
add_code("COPY requirements.txt .")
add_code("RUN pip install --no-cache-dir -r requirements.txt")
add_code("COPY src/ src/")
add_code("COPY models/ models/")
add_code("COPY data/ data/")
add_code("EXPOSE 8000")
add_code('CMD ["uvicorn", "src.heart_disease_model.app:app", "--host", "0.0.0.0", "--port", "8000"]')

add_heading("API Endpoints", level=2)
add_table(
    ["Endpoint", "Method", "Description"],
    [
        ["/health", "GET", "Health check"],
        ["/predict", "POST", "Predict heart disease risk"],
        ["/metrics", "GET", "Prometheus metrics"],
        ["/docs", "GET", "Swagger UI"],
    ]
)

add_heading("Sample Request & Response", level=2)
add_para("Request:", bold=True)
add_code('{"age":63,"sex":1,"cp":1,"trestbps":145,"chol":233,"fbs":1,"restecg":2,"thalach":150,"exang":0,"oldpeak":2.3,"slope":3,"ca":0,"thal":6}')
add_para("Response:", bold=True)
add_code('{"prediction":0,"confidence":0.597,"risk_label":"Low Risk"}')

add_heading("Docker Screenshot", level=2)
add_image(SCREENSHOTS / "docker_run.png", 5.5)

add_heading("API Test Screenshot", level=2)
add_image(SCREENSHOTS / "api_test.png", 5.5)

doc.add_page_break()

# === 8. PRODUCTION DEPLOYMENT ===
add_heading("8. Production Deployment (Kubernetes)")

add_heading("Deployment Configuration", level=2)
add_table(
    ["Feature", "Configuration"],
    [
        ["Replicas", "2 (high availability)"],
        ["Health Checks", "Liveness + Readiness on /health"],
        ["Resource Limits", "512Mi memory, 500m CPU"],
        ["Service Type", "LoadBalancer (port 80 -> 8000)"],
        ["Auto-restart", "On health check failure"],
    ]
)

add_heading("Deployment Commands", level=2)
add_code("kubectl apply -f k8s/deployment.yaml")
add_code("kubectl get pods")
add_code("kubectl get svc heart-disease-api-service")

add_heading("Kubernetes Screenshot", level=2)
add_image(SCREENSHOTS / "k8s_pods.png", 5.5)

doc.add_page_break()

# === 9. MONITORING ===
add_heading("9. Monitoring & Logging")

add_heading("Application Logging", level=2)
add_para("Every prediction is logged with timestamp, result, confidence, and latency:")
add_code("2026-07-12 15:27:39 INFO Prediction: Low Risk, Confidence: 0.597, Latency: 0.0015s")

add_heading("Prometheus Metrics", level=2)
add_para("Three custom metrics exposed at /metrics:")
add_table(
    ["Metric", "Type", "Description"],
    [
        ["prediction_requests_total", "Counter", "Total prediction requests"],
        ["prediction_latency_seconds", "Histogram", "Prediction latency"],
        ["positive_predictions_total", "Counter", "Positive (disease) predictions"],
    ]
)

add_heading("Monitoring Stack (docker-compose)", level=2)
add_table(
    ["Service", "Port", "Purpose"],
    [
        ["API", "8000", "Model serving"],
        ["Prometheus", "9090", "Metrics collection"],
        ["Grafana", "3000", "Dashboard visualization"],
    ]
)

doc.add_page_break()

# === 10. CONCLUSION ===
add_heading("10. Setup Instructions & Conclusion")

add_heading("Quick Start", level=2)
add_code("git clone https://github.com/sakthisakunthala/heart-disease-mlops.git")
add_code("cd heart-disease-mlops")
add_code("python -m venv venv && venv\\Scripts\\activate")
add_code("pip install -r requirements.txt")
add_code("python -m src.heart_disease_model.data_processing")
add_code("python -m src.heart_disease_model.train")
add_code("pytest tests/ -v")
add_code("uvicorn src.heart_disease_model.app:app --port 8000")

add_heading("Deliverables Summary", level=2)
add_table(
    ["#", "Task", "Marks", "Status"],
    [
        ["1", "Data Acquisition & EDA", "5", "Complete"],
        ["2", "Feature Engineering & Model Dev", "8", "Complete"],
        ["3", "Experiment Tracking (MLflow)", "5", "Complete"],
        ["4", "Model Packaging & Reproducibility", "7", "Complete"],
        ["5", "CI/CD Pipeline & Testing", "8", "Complete"],
        ["6", "Model Containerization", "5", "Complete"],
        ["7", "Production Deployment (K8s)", "7", "Complete"],
        ["8", "Monitoring & Logging", "3", "Complete"],
        ["9", "Documentation & Reporting", "2", "Complete"],
        ["", "Total", "50", ""],
    ]
)

add_heading("Repository", level=2)
add_para("GitHub: https://github.com/sakthisakunthala/heart-disease-mlops", bold=True)

# Save
output_path = BASE / "docs" / "MLOps_Assignment_Report.docx"
doc.save(str(output_path))
print(f"Report saved to: {output_path}")
