"""FastAPI service for the saved models."""

from enum import Enum

from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, StrictBool, StrictFloat, StrictInt, StrictStr

from mlops_lab.modeling import TASKS, FeatureError, load_model, model_path, predict

app = FastAPI(title="BSD3513 Lab 6 prediction API", version="1.0.0")
Task = Enum("Task", {t: t for t in TASKS}, type=str)

EXAMPLE = {
    "PT08.S1(CO)": 1360,
    "PT08.S2(NMHC)": 1046,
    "PT08.S3(NOx)": 1056,
    "PT08.S4(NO2)": 1692,
    "PT08.S5(O3)": 1268,
    "T": 13.6,
    "RH": 48.9,
    "AH": 0.7578,
    "Hour": 18,
}


class PredictRequest(BaseModel):
    features: dict[str, StrictInt | StrictFloat | StrictStr | StrictBool | None]
    model_config = {"json_schema_extra": {"examples": [{"features": EXAMPLE}]}}


class PredictResponse(BaseModel):
    task: str
    target: str | None
    model: str
    prediction: int | float | str
    probabilities: dict[str, float] | None = None
    warnings: list[str]


_cache = {}


def get_model(task):
    """Load the model once, and again only when its file changes."""
    try:
        modified = model_path(task).stat().st_mtime_ns
    except FileNotFoundError:
        raise HTTPException(404, f"No saved {task} model. Run mlops_lab.train_custom first.")
    if _cache.get(task, (None,))[0] != modified:
        _cache[task] = (modified, load_model(task))
    return _cache[task][1]


@app.get("/health")
def health():
    return {"status": "ok", "models": [t for t in TASKS if model_path(t).exists()]}


@app.get("/models/{task}")
def model_info(task: Task):
    return get_model(task.value)["meta"]


@app.post("/predict/custom/{task}")
def predict_custom(task: Task, request: PredictRequest) -> PredictResponse:
    try:
        return PredictResponse(**predict(get_model(task.value), request.features))
    except FeatureError as error:
        raise RequestValidationError(
            [
                {
                    "type": "feature_error",
                    "loc": ("body", "features", name),
                    "msg": message,
                    "input": request.features.get(name),
                }
                for name, message in error.problems
            ]
        )
