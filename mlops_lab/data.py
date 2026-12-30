"""Load a CSV or Excel table and describe it."""

import pandas as pd

MIN_ROWS = 100
MAX_CATEGORIES = 30


def load_table(source, name=None):
    """Read a CSV or Excel file from a path or an uploaded file."""
    name = str(name or source).lower()
    if name.endswith((".xlsx", ".xls")):
        df = pd.read_excel(source)
    elif name.endswith(".csv"):
        df = pd.read_csv(source, sep=None, engine="python")
    else:
        raise ValueError("Use a .csv, .xlsx or .xls file.")
    df.columns = [str(c).strip() for c in df.columns]
    if len(df) < MIN_ROWS:
        raise ValueError(f"The dataset has {len(df)} rows; at least {MIN_ROWS} are needed.")
    return df


def usable_features(df, target=None):
    """Numeric columns, plus text columns with few enough values to one-hot encode."""
    features = []
    for column in df.columns.drop(target) if target else df.columns:
        distinct = df[column].nunique()
        if distinct < 2:
            continue
        if pd.api.types.is_numeric_dtype(df[column]) or distinct <= MAX_CATEGORIES:
            features.append(column)
    return features


def summarise_columns(df):
    """One row per column: type, missing values and distinct values."""
    return pd.DataFrame(
        {
            "Column": df.columns,
            "Type": [str(t) for t in df.dtypes],
            "Missing": df.isna().sum().to_numpy(),
            "Missing %": (df.isna().mean() * 100).round(1).to_numpy(),
            "Distinct": df.nunique().to_numpy(),
        }
    )
