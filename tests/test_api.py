import pandas as pd
import pytest
from fastapi.testclient import TestClient

import app as api
import model_utils

VALID_LISTING = {
    "latitude": 51.5,
    "longitude": -0.12,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 1,
    "neighbourhood_cleansed": "Camden",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


@pytest.fixture
def client(fitted_pipeline, tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    model_utils.save_model(fitted_pipeline, str(model_path))
    monkeypatch.setattr(api, "MODEL_PATH", model_path)
    with TestClient(api.app) as test_client:
        yield test_client


def test_predict_returns_price(client, fitted_pipeline):
    response = client.post("/predict", json=VALID_LISTING)

    assert response.status_code == 200
    body = response.json()
    assert list(body) == ["predicted_price"]
    assert isinstance(body["predicted_price"], float)

    row = pd.DataFrame([VALID_LISTING])[api.NUMERIC_FEATURES + api.CATEGORICAL_FEATURES]
    assert body["predicted_price"] == pytest.approx(fitted_pipeline.predict(row)[0])


def test_predict_works_without_optional_fields(client):
    payload = {k: v for k, v in VALID_LISTING.items()
               if k not in ("bathrooms", "bedrooms", "beds", "minimum_nights")}

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    assert "predicted_price" in response.json()


def test_predict_works_with_unknown_category(client):
    payload = dict(VALID_LISTING, neighbourhood_cleansed="Незнакомый район")

    response = client.post("/predict", json=payload)

    assert response.status_code == 200


def test_predict_rejects_missing_required_field(client):
    payload = {k: v for k, v in VALID_LISTING.items() if k != "latitude"}

    response = client.post("/predict", json=payload)

    assert response.status_code == 422


def test_predict_rejects_wrong_type(client):
    payload = dict(VALID_LISTING, latitude="не число")

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
