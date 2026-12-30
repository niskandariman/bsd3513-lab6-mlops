import io

import numpy as np
import pytest

from mlops_lab.data import load_table, usable_features
from mlops_lab.modeling import ESTIMATORS, FeatureError, check_features, predict, train


@pytest.mark.parametrize("model", ESTIMATORS["regression"])
def test_regression_beats_baseline(table, model):
    meta = train("regression", table, target="y", model=model)["meta"]
    assert meta["metrics"]["mae"] < meta["baseline"]["mae"] / 2


@pytest.mark.parametrize("model", ESTIMATORS["classification"])
def test_classification_predicts_label_and_probabilities(table, model):
    bundle = train("classification", table, target="colour", features=["x", "noise"], model=model)
    result = predict(bundle, {"x": 2.0, "noise": 0.0})
    assert result["prediction"] == "red"
    assert sum(result["probabilities"].values()) == pytest.approx(1)


def test_clustering_returns_requested_number_of_clusters(table):
    bundle = train("clustering", table, features=["x", "noise"], k=4)
    assert bundle["test"]["cluster"].nunique() == 4
    assert predict(bundle, {"x": 0.0, "noise": 0.0})["prediction"] in range(4)


def test_ordered_split_tests_on_the_last_rows(table):
    test = train("regression", table, target="y", split="ordered", test_size=0.25)["test"]
    assert list(test.index) == list(range(150, 200))


def test_missing_values_are_handled(table):
    table.loc[:20, "x"] = np.nan
    table.loc[30:40, "colour"] = None
    table.loc[50:60, "y"] = np.nan
    assert train("regression", table, target="y")["meta"]["rows"] == 189


def test_value_outside_training_range_gives_warning(table):
    meta = train("regression", table, target="y", features=["x"])["meta"]
    assert check_features(meta, {"x": 0.0})[1] == []
    assert "outside the training range" in check_features(meta, {"x": 999})[1][0]


@pytest.mark.parametrize("value", ["high", True, None, float("nan"), 10**400])
def test_invalid_number_is_rejected(table, value):
    meta = train("regression", table, target="y", features=["x"])["meta"]
    with pytest.raises(FeatureError):
        check_features(meta, {"x": value})


def test_bad_target_is_rejected(table):
    with pytest.raises(ValueError, match="not in the dataset"):
        train("regression", table, target="missing")
    with pytest.raises(ValueError, match="numeric target"):
        train("regression", table, target="colour")


def test_small_dataset_is_rejected():
    with pytest.raises(ValueError, match="at least 100"):
        load_table(io.StringIO("a,b\n1,2\n"), "small.csv")


def test_identifier_text_columns_are_not_features(table):
    table["id"] = [f"row-{i}" for i in range(len(table))]
    assert "id" not in usable_features(table, "y")
