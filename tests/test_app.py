import pytest
from streamlit.testing.v1 import AppTest

from mlops_lab import client


def test_home_page_gives_a_prediction(monkeypatch):
    monkeypatch.delenv("API_URL", raising=False)
    app = AppTest.from_file("../Home.py", default_timeout=60).run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.metric[0].value.endswith("mg/m³")


def test_client_uses_the_api_when_api_url_is_set(monkeypatch):
    class Response:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"prediction": 1.5}

    calls = []
    monkeypatch.setenv("API_URL", "http://api:8000/")
    monkeypatch.setattr(client.requests, "post", lambda url, **kw: calls.append(url) or Response())
    assert client.predict_saved("regression", {"x": 1})["prediction"] == 1.5
    assert calls == ["http://api:8000/predict/custom/regression"]


@pytest.mark.parametrize("task", ["regression", "classification", "clustering"])
def test_task_pages_open(task):
    app = AppTest.from_file(f"../views/{task}.py", default_timeout=60).run()
    assert not app.exception
    assert app.info[0].value == "Upload a dataset to start."
