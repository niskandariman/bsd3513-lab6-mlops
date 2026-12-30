"""Streamlit page shared by the regression, classification and clustering tasks."""

import pandas as pd
import requests
import streamlit as st

from mlops_lab.client import predict_saved, saved_model_info
from mlops_lab.data import load_table, summarise_columns, usable_features
from mlops_lab.modeling import ESTIMATORS, FeatureError, predict, train


def render(task):
    st.title(f"{task.capitalize()}: use your own data")
    file = st.file_uploader("Dataset (CSV or Excel, at least 100 rows)", type=["csv", "xlsx", "xls"])
    if file is None:
        st.info("Upload a dataset to start.")
        return
    try:
        df = load_table(file, file.name)
    except Exception as error:  # any unreadable upload should show a message, not a traceback
        st.error(f"This file could not be read. {error}")
        return
    explore_tab, train_tab, history_tab, predict_tab = st.tabs(
        ["Explore", "Train", "Experiment history", "Predict"]
    )
    with explore_tab:
        explore(df)
    with train_tab:
        train_form(task, df, file.name)
    with history_tab:
        history(task)
    with predict_tab:
        bundle = st.session_state.get(f"bundle_{task}")
        if bundle:
            st.caption(f"Using run {bundle['run']}, trained in this session.")
            prediction_form(bundle["meta"], lambda v: predict(bundle, v), key=f"session_{task}")
        else:
            st.info("Train a model first.")


def explore(df):
    rows, columns, missing = st.columns(3)
    rows.metric("Rows", f"{len(df):,}")
    columns.metric("Columns", df.shape[1])
    missing.metric("Missing cells", f"{int(df.isna().sum().sum()):,}")
    st.subheader("Columns")
    st.dataframe(summarise_columns(df), hide_index=True)
    numbers = df.select_dtypes("number")
    if numbers.empty:
        return
    st.subheader("Summary statistics")
    st.dataframe(numbers.describe().T.round(2))
    st.subheader("Correlation")
    st.dataframe(numbers.corr().round(2))
    st.subheader("Distribution")
    column = st.selectbox("Column", numbers.columns, index=len(numbers.columns) - 1)
    counts = pd.cut(numbers[column], 30).value_counts().sort_index()
    bins = pd.DataFrame({column: [round(i.mid, 3) for i in counts.index], "Rows": counts.to_numpy()})
    st.bar_chart(bins, x=column, y="Rows")


def train_form(task, df, dataset):
    settings = {}
    if task == "clustering":
        features = st.multiselect("Features", df.columns, default=usable_features(df))
        settings["k"] = st.slider("Number of clusters (k)", 2, 10, 3)
        target = None
    else:
        target = st.selectbox("Target column", df.columns, index=len(df.columns) - 1)
        features = st.multiselect(
            "Features", df.columns.drop(target), default=usable_features(df, target)
        )
        left, middle, right = st.columns(3)
        settings["model"] = left.selectbox("Model", list(ESTIMATORS[task]))
        settings["split"] = middle.selectbox(
            "Train/test split",
            ["ordered", "random"],
            help="Ordered keeps the last rows for testing. Use it when rows are in time order.",
        )
        settings["test_size"] = right.slider("Test size", 0.1, 0.4, 0.2, 0.05)
    if not st.button("Train model", type="primary"):
        return
    try:
        with st.spinner("Training..."):
            bundle = train(task, df, target=target, features=features, **settings)
    except ValueError as error:
        st.error(str(error))
        return
    runs = st.session_state.setdefault(f"runs_{task}", [])
    bundle["run"] = len(runs) + 1
    st.session_state[f"bundle_{task}"] = bundle
    meta = bundle["meta"]
    runs.append(
        {
            "Run": bundle["run"],
            "Dataset": dataset,
            "Target": target or "-",
            "Features": len(features),
            **meta["settings"],
            **meta["metrics"],
            **{f"baseline_{k}": v for k, v in meta["baseline"].items()},
        }
    )
    show_result(bundle)


def show_result(bundle):
    meta = bundle["meta"]
    st.success(f"Run {bundle['run']} finished.")
    boxes = st.columns(len(meta["metrics"]))
    for box, (name, value) in zip(boxes, meta["metrics"].items(), strict=True):
        box.metric(name, f"{value:.3f}")
    if meta["baseline"]:
        scores = ", ".join(f"{k} {v:.3f}" for k, v in meta["baseline"].items())
        st.caption(f"Baseline (always predicts the average or most common value): {scores}")
    test = bundle["test"]
    if meta["task"] == "regression":
        st.scatter_chart(test, x="actual", y="predicted", size=12)
    elif meta["task"] == "classification":
        st.write("Confusion matrix (rows are actual classes)")
        st.dataframe(pd.crosstab(test["actual"], test["predicted"]))
    else:
        st.bar_chart(test["cluster"].value_counts().sort_index(), x_label="Cluster", y_label="Rows")


def history(task):
    runs = st.session_state.get(f"runs_{task}")
    if not runs:
        st.info("No runs yet.")
        return
    table = pd.DataFrame(runs)
    st.dataframe(table.round(3), hide_index=True)
    st.download_button("Download history", table.to_csv(index=False), f"{task}_history.csv")


def predict_with_saved_model(task, unit=""):
    try:
        meta = saved_model_info(task)
    except requests.RequestException:
        st.error("The prediction API is not reachable. Check that it is running.")
        return
    if meta is None:
        st.info(f"No saved {task} model. Train one with mlops_lab.train_custom.")
        return
    prediction_form(meta, lambda values: predict_saved(task, values), f"saved_{task}", unit)
    metrics = ", ".join(f"{k} {v:.3f}" for k, v in meta["metrics"].items())
    st.caption(f"Model: {meta['settings']['model']}, trained on {meta['train_rows']:,} rows. {metrics}")


def prediction_form(meta, predict_values, key, unit=""):
    with st.form(key):
        values = {}
        boxes = st.columns(3)
        for i, feature in enumerate(meta["features"]):
            box, name = boxes[i % 3], feature["name"]
            if feature["type"] == "number":
                values[name] = box.number_input(name, value=feature["median"], format="%.4g")
            else:
                values[name] = box.selectbox(name, feature["options"])
        submitted = st.form_submit_button("Predict", type="primary")
    if not submitted:
        return
    try:
        result = predict_values(values)
    except FeatureError as error:
        st.error(str(error))
        return
    except requests.RequestException:
        st.error("The prediction API did not respond. Try again.")
        return
    value = result["prediction"]
    value = f"{value:.2f} {unit}".strip() if isinstance(value, float) else str(value)
    st.metric(meta["target"] or "Cluster", value)
    if result.get("probabilities"):
        st.dataframe(pd.Series(result["probabilities"], name="Probability").round(3))
    for warning in result["warnings"]:
        st.warning(warning)
