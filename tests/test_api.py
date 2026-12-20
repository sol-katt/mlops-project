import pickle

import numpy as np
import pytest

from fastapi.testclient import TestClient

from src.api import app
from src.pipeline import FEATURES


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(fitted_pipeline, f)

    monkeypatch.setenv(
        "MODEL_PATH",
        str(model_path)
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict(client, sample_data, fitted_pipeline):
    X = sample_data[FEATURES].iloc[[0]]

    payload = X.iloc[0].to_dict()

    response = client.post(
        "/predict",
        json=payload
    )

    assert response.status_code == 200

    result = response.json()

    assert "prediction" in result
    assert isinstance(result["prediction"], (int, float))

    expected = fitted_pipeline.predict(X)[0]

    assert np.isclose(
        result["prediction"],
        expected
    )


def test_invalid_request(client):
    response = client.post(
        "/predict",
        json={"latitude": 51.43}
    )

    assert response.status_code == 422
