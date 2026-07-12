"""Unit tests for data processing and model pipeline."""
import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from heart_disease_model.data_processing import load_data, get_feature_target, COLUMNS


class TestDataProcessing:
    def test_load_data_shape(self):
        df = load_data()
        assert df.shape[1] == 14
        assert len(df) > 200

    def test_no_missing_values(self):
        df = load_data()
        assert df.isnull().sum().sum() == 0

    def test_binary_target(self):
        df = load_data()
        assert set(df["target"].unique()) == {0, 1}

    def test_feature_target_split(self):
        df = load_data()
        X, y = get_feature_target(df)
        assert "target" not in X.columns
        assert len(X) == len(y)

    def test_column_names(self):
        df = load_data()
        assert list(df.columns) == COLUMNS


class TestModel:
    @pytest.fixture
    def trained_model(self):
        model_path = Path(__file__).parent.parent / "models" / "best_model.pkl"
        if not model_path.exists():
            pytest.skip("Model not trained yet")
        import joblib
        return joblib.load(model_path)

    def test_model_prediction_shape(self, trained_model):
        X_sample = np.array([[63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6]])
        pred = trained_model.predict(X_sample)
        assert pred.shape == (1,)

    def test_model_prediction_values(self, trained_model):
        X_sample = np.array([[63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6]])
        pred = trained_model.predict(X_sample)
        assert pred[0] in [0, 1]

    def test_model_proba(self, trained_model):
        X_sample = np.array([[63, 1, 1, 145, 233, 1, 2, 150, 0, 2.3, 3, 0, 6]])
        proba = trained_model.predict_proba(X_sample)
        assert proba.shape == (1, 2)
        assert abs(proba.sum() - 1.0) < 1e-6
