import numpy as np
import pandas as pd
import pytest

from credit_scoring import SnapshotPredictor


class FakeModel:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities)
        self.classes_ = np.asarray(["Poor", "Standard", "Good"])

    def predict_proba(self, data):
        return np.tile(self.probabilities, (len(data), 1))


@pytest.fixture
def predictor():
    metadata = {
        "model_version": "test_v1",
        "class_order": ["Poor", "Standard", "Good"],
        "feature_columns": ["Age", "Occupation"],
        "categorical_features": ["Occupation"],
        "voting_members": [
            "decision_tree",
            "random_forest",
            "catboost",
        ],
        "voting_weights": [1 / 3, 1 / 3, 1 / 3],
    }

    return SnapshotPredictor(
        tree=FakeModel([0.60, 0.30, 0.10]),
        random_forest=FakeModel([0.45, 0.40, 0.15]),
        catboost=FakeModel([0.30, 0.50, 0.20]),
        metadata=metadata,
    )


@pytest.fixture
def sample_data():
    return pd.DataFrame(
        {
            "ID": ["ID_1"],
            "Age": [30],
            "Occupation": ["Engineer"],
        }
    )


def test_predict_proba_averages_model_probabilities(predictor, sample_data):
    probabilities = predictor.predict_proba(sample_data)
    expected = np.array([[0.45, 0.40, 0.15]])

    np.testing.assert_allclose(probabilities.to_numpy(), expected)


def test_probabilities_sum_to_one(predictor, sample_data):
    probabilities = predictor.predict_proba(sample_data)

    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)


def test_predict_returns_class_and_metadata(predictor, sample_data):
    result = predictor.predict(sample_data)

    assert result.loc[0, "predicted_class"] == "Poor"
    assert result.loc[0, "max_probability"] == pytest.approx(0.45)
    assert result.loc[0, "model_version"] == "test_v1"
    assert result.loc[0, "ID"] == "ID_1"


def test_missing_feature_raises_error(predictor, sample_data):
    invalid_data = sample_data.drop(columns="Age")

    with pytest.raises(ValueError, match="Отсутствуют обязательные признаки"):
        predictor.predict(invalid_data)


def test_empty_dataframe_raises_error(predictor, sample_data):
    empty_data = sample_data.iloc[0:0]

    with pytest.raises(ValueError, match="не должен быть пустым"):
        predictor.predict(empty_data)
