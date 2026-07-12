"""Model training with experiment tracking via MLflow."""
import numpy as np
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    roc_auc_score, classification_report
)
from .data_processing import load_data, get_feature_target

MODEL_DIR = Path(__file__).parent.parent.parent / "models"


def build_pipeline(model):
    """Create sklearn pipeline with scaling + model."""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def evaluate_model(pipeline, X_test, y_test):
    """Compute evaluation metrics."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def train_and_log(model, model_name, X_train, X_test, y_train, y_test):
    """Train model, evaluate, and log to MLflow."""
    with mlflow.start_run(run_name=model_name):
        pipeline = build_pipeline(model)

        # Cross-validation
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring="roc_auc")
        mlflow.log_metric("cv_roc_auc_mean", cv_scores.mean())
        mlflow.log_metric("cv_roc_auc_std", cv_scores.std())

        # Train and evaluate
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)

        # Log params and metrics
        mlflow.log_params(model.get_params())
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, model_name)

        print(f"\n{model_name}: {metrics}")
        print(f"  CV ROC-AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        return pipeline, metrics


def train():
    """Main training routine."""
    df = load_data()
    X, y = get_feature_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("heart-disease-classification")

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        ),
    }

    best_pipeline, best_score, best_name = None, 0, ""
    for name, model in models.items():
        pipeline, metrics = train_and_log(
            model, name, X_train, X_test, y_train, y_test
        )
        if metrics["roc_auc"] > best_score:
            best_pipeline, best_score, best_name = pipeline, metrics["roc_auc"], name

    # Save best model
    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / "best_model.pkl"
    joblib.dump(best_pipeline, model_path)
    print(f"\nBest model: {best_name} (ROC-AUC={best_score:.4f})")
    print(f"Saved to: {model_path}")
    return best_pipeline


if __name__ == "__main__":
    train()
