import numpy as np
import pandas as pd
import pytest

from mlops_lab import modeling


@pytest.fixture
def table():
    rng = np.random.default_rng(0)
    x = rng.normal(size=200)
    return pd.DataFrame(
        {
            "x": x,
            "noise": rng.normal(size=200),
            "colour": np.where(x > 0, "red", "blue"),
            "y": 3 * x + rng.normal(scale=0.1, size=200),
        }
    )


@pytest.fixture
def models_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(modeling, "MODELS_DIR", tmp_path)
    return tmp_path
