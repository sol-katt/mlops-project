import pickle

import numpy as np

from src.pipeline import FEATURES


def test_preprocessing(sample_data, fitted_pipeline):
    X = sample_data[FEATURES]

    transformed = fitted_pipeline.named_steps[
        "preprocessor"
    ].transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


def test_prediction_count(sample_data, fitted_pipeline):
    X = sample_data[FEATURES]

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == len(X)
    assert np.isfinite(predictions).all()


def test_unknown_category(sample_data, fitted_pipeline):
    X = sample_data[FEATURES].iloc[[0]].copy()

    X["neighbourhood_cleansed"] = "Unknown district"

    predictions = fitted_pipeline.predict(X)

    assert len(predictions) == 1
    assert np.isfinite(predictions).all()


def test_model_serialization(
    sample_data, fitted_pipeline, tmp_path
):
    X = sample_data[FEATURES]

    predictions_before = fitted_pipeline.predict(X)

    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(fitted_pipeline, f)

    with open(model_path, "rb") as f:
        loaded_pipeline = pickle.load(f)

    predictions_after = loaded_pipeline.predict(X)

    np.testing.assert_allclose(
        predictions_before,
        predictions_after
    )
