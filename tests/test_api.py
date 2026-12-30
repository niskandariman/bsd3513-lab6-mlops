import pytest
from fastapi.testclient import TestClient

from api.main import EXAMPLE, app
from mlops_lab.modeling import save_model, train

client = TestClient(app)
URL = "/predict/custom/regression"


@pytest.fixture
def saved(table, models_dir):
    save_model(train("regression", table, target="y", features=["x", "colour"]))


def test_valid_request(saved):
    response = client.post(URL, json={"features": {"x": 1, "colour": "red"}})
    assert response.status_code == 200
    assert response.json()["prediction"] == pytest.approx(3, abs=0.6)


@pytest.mark.parametrize(
    "features",
    [
        {"x": "high", "colour": "red"},
        {"x": 1, "colour": 5},
        {"x": 1},
        {"x": 1, "colour": "red", "extra": 1},
        {"x": True, "colour": "red"},
        {"x": [1], "colour": "red"},
    ],
)
def test_invalid_request_returns_422(saved, features):
    response = client.post(URL, json={"features": features})
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"][:2] == ["body", "features"]


def test_untrained_task_returns_404(models_dir):
    assert client.post("/predict/custom/clustering", json={"features": {}}).status_code == 404


def test_unknown_task_returns_422():
    assert client.post("/predict/custom/other", json={"features": {}}).status_code == 422


def test_committed_model_answers_the_documented_example():
    assert "regression" in client.get("/health").json()["models"]
    response = client.post(URL, json={"features": EXAMPLE})
    assert response.status_code == 200
    # The first row of the raw dataset; the reference analyser measured 2.6 mg/m3.
    assert response.json()["prediction"] == pytest.approx(2.6, abs=1)
