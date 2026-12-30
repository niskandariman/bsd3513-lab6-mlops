"""Train, evaluate, save, load and use models for the three project types."""

import math
import os
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import KFold, TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from mlops_lab.data import usable_features

TASKS = ("regression", "classification", "clustering")
SPLITS = ("ordered", "random")
SEED = 42
MAX_CLASSES = 20
MODELS_DIR = Path(os.getenv("MODELS_DIR", Path(__file__).resolve().parent.parent / "models"))

ESTIMATORS = {
    "regression": {
        "linear": lambda: LinearRegression(),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=150, min_samples_leaf=3, n_jobs=2, random_state=SEED
        ),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=SEED),
    },
    "classification": {
        "logistic": lambda: LogisticRegression(max_iter=1000),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=150, min_samples_leaf=3, n_jobs=2, random_state=SEED
        ),
        "gradient_boosting": lambda: HistGradientBoostingClassifier(random_state=SEED),
    },
}


class FeatureError(ValueError):
    """The input features do not match what the model was trained on."""

    def __init__(self, problems):
        self.problems = problems  # list of (feature, message)
        super().__init__("; ".join(f"{name}: {message}" for name, message in problems))


def _preprocessor(X):
    numeric = X.select_dtypes("number").columns.tolist()
    text = [c for c in X.columns if c not in numeric]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    return ColumnTransformer(
        [
            ("number", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("text", make_pipeline(SimpleImputer(strategy="most_frequent"), encoder), text),
        ]
    )


def _scores(task, y_true, y_pred):
    if task == "regression":
        return {
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "rmse": float(root_mean_squared_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred)),
        }
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
    }


def _describe_features(X):
    described = []
    for column in X.columns:
        values = X[column].dropna()
        if pd.api.types.is_numeric_dtype(values):
            stats = {k: float(getattr(values, k)()) for k in ("min", "max", "median")}
            described.append({"name": column, "type": "number", **stats})
        else:
            options = sorted(values.unique())
            described.append({"name": column, "type": "text", "options": options})
    return described


def _prepare(df, features):
    """Numbers become floats; everything else becomes text."""
    X = df[features].copy()
    for column in features:
        values = X[column]
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
            X[column] = values.astype(float)
        else:
            X[column] = [np.nan if pd.isna(v) else str(v) for v in values]
            X[column] = X[column].astype(object)
    return X


def train(task, df, target=None, features=None, model=None, split="ordered", test_size=0.2, k=3):
    """Train one model. Returns the fitted pipeline, its metadata and the test predictions."""
    if task not in TASKS:
        raise ValueError(f"Unknown task '{task}'. Use one of: {', '.join(TASKS)}.")
    if task == "clustering":
        target = None
    elif target not in df.columns:
        raise ValueError(f"Target column '{target}' is not in the dataset.")
    else:
        df = df.dropna(subset=[target])
    features = list(features or usable_features(df, target))
    bad = [f for f in features if f not in df.columns or f == target]
    if bad or not features:
        raise ValueError(f"These features cannot be used: {bad or 'none selected'}")
    X = _prepare(df, features)
    meta = {
        "task": task,
        "target": target,
        "rows": len(df),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    if task == "clustering":
        return _train_clusters(X, meta, k)
    return _train_supervised(task, X, df[target], meta, model, split, test_size)


def _train_supervised(task, X, y, meta, model, split, test_size):
    model = model or "gradient_boosting"
    if model not in ESTIMATORS[task]:
        raise ValueError(f"Unknown model '{model}'. Use one of: {', '.join(ESTIMATORS[task])}.")
    if split not in SPLITS:
        raise ValueError(f"Unknown split '{split}'. Use one of: {', '.join(SPLITS)}.")
    if task == "regression" and not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression needs a numeric target column.")
    if task == "classification":
        if y.nunique() > MAX_CLASSES:
            raise ValueError(f"The target has more than {MAX_CLASSES} classes; try regression.")
        y = y.astype(str)

    shuffle = split == "random"
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, shuffle=shuffle, random_state=SEED if shuffle else None
    )
    pipeline = make_pipeline(_preprocessor(X_train), ESTIMATORS[task][model]())
    folds = KFold(5, shuffle=True, random_state=SEED) if shuffle else TimeSeriesSplit(5)
    scoring = "neg_mean_absolute_error" if task == "regression" else "f1_macro"
    cv = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring=scoring)
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    dummy = DummyRegressor() if task == "regression" else DummyClassifier()
    baseline = dummy.fit(X_train, y_train).predict(X_test)

    # Ranges come from the training rows only, so warnings reflect what the model has seen.
    meta["features"] = _describe_features(X_train)
    meta["train_rows"] = len(X_train)
    meta["settings"] = {"model": model, "split": split, "test_size": test_size}
    meta["metrics"] = _scores(task, y_test, predicted)
    meta["metrics"]["cv_mae" if task == "regression" else "cv_f1_macro"] = float(abs(cv.mean()))
    meta["baseline"] = _scores(task, y_test, baseline)
    test = pd.DataFrame({"actual": y_test, "predicted": predicted})
    return {"pipeline": pipeline, "meta": meta, "test": test}


def _train_clusters(X, meta, k):
    pipeline = make_pipeline(_preprocessor(X), KMeans(n_clusters=k, n_init=10, random_state=SEED))
    labels = pipeline.fit_predict(X)
    scaled = pipeline[:-1].transform(X)
    size = min(len(X), 3000)
    silhouette = silhouette_score(scaled, labels, sample_size=size, random_state=SEED)
    meta["features"] = _describe_features(X)
    meta["train_rows"] = len(X)
    meta["settings"] = {"model": "kmeans", "k": k}
    meta["metrics"] = {
        "silhouette": float(silhouette),
        "inertia": float(pipeline[-1].inertia_),
    }
    meta["baseline"] = {}
    return {"pipeline": pipeline, "meta": meta, "test": pd.DataFrame({"cluster": labels})}


def model_path(task):
    return MODELS_DIR / f"custom_{task}.joblib"


def save_model(bundle):
    path = model_path(bundle["meta"]["task"])
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": bundle["pipeline"], "meta": bundle["meta"]}, path, compress=3)
    return path


def load_model(task):
    """Load a saved model. Raises FileNotFoundError when the task has not been trained."""
    return joblib.load(model_path(task))


def check_features(meta, values):
    """Return clean values and range warnings, or raise FeatureError."""
    known = {f["name"]: f for f in meta["features"]}
    problems = [(name, "unknown feature") for name in values if name not in known]
    clean, warnings = {}, []
    for name, feature in known.items():
        value = values.get(name)
        if value is None:
            problems.append((name, "a value is required"))
        elif feature["type"] == "number":
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if not is_number or abs(value) > 1e300 or not math.isfinite(value):
                problems.append((name, "must be a number"))
                continue
            clean[name] = float(value)
            if not feature["min"] <= value <= feature["max"]:
                warnings.append(
                    f"{name} = {value:g} is outside the training range "
                    f"({feature['min']:g} to {feature['max']:g})."
                )
        elif not isinstance(value, str):
            problems.append((name, "must be text"))
        else:
            clean[name] = value
            if value not in feature["options"]:
                warnings.append(f"{name} = '{value}' was not seen in training.")
    if problems:
        raise FeatureError(problems)
    return clean, warnings


def predict(bundle, values):
    """Predict one row. The API and the web app both use this function."""
    meta, pipeline = bundle["meta"], bundle["pipeline"]
    clean, warnings = check_features(meta, values)
    row = pd.DataFrame([clean])[[f["name"] for f in meta["features"]]]
    raw = pipeline.predict(row)[0]
    result = {
        "task": meta["task"],
        "target": meta["target"],
        "model": meta["settings"]["model"],
        "warnings": warnings,
    }
    if meta["task"] == "regression":
        result["prediction"] = float(raw)
    elif meta["task"] == "classification":
        result["prediction"] = str(raw)
        chances = pipeline.predict_proba(row)[0]
        result["probabilities"] = {
            str(c): float(p) for c, p in zip(pipeline.classes_, chances, strict=True)
        }
    else:
        result["prediction"] = int(raw)
    return result
