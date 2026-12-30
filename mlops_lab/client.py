"""Get predictions from the API when API_URL is set, otherwise from the local model file."""

import os

import requests

from mlops_lab.modeling import FeatureError, load_model, predict

TIMEOUT = 15


def api_url():
    return os.getenv("API_URL", "").rstrip("/")


def saved_model_info(task):
    """Metadata of the saved model, or None when there is no saved model."""
    if api_url():
        response = requests.get(f"{api_url()}/models/{task}", timeout=TIMEOUT)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()
    try:
        return load_model(task)["meta"]
    except FileNotFoundError:
        return None


def predict_saved(task, values):
    if not api_url():
        return predict(load_model(task), values)
    response = requests.post(
        f"{api_url()}/predict/custom/{task}", json={"features": values}, timeout=TIMEOUT
    )
    if response.status_code == 422:
        raise FeatureError([(e["loc"][-1], e["msg"]) for e in response.json()["detail"]])
    response.raise_for_status()
    return response.json()
