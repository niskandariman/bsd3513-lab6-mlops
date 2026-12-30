"""Figures and numbers for the report: data problems, daily pattern and missed CO peaks.

python scripts/analyse_air_quality.py path/to/AirQualityUCI.csv output_folder
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import TimeSeriesSplit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mlops_lab.data import usable_features
from mlops_lab.modeling import train

TARGET = "CO(GT)"
HIGH = 4.0  # mg/m3, the WHO (2021) 24-hour guideline value, used here to mark high-CO hours
BLUE, ORANGE, GREY = "#2a6fb0", "#d9731a", "#8a8a8a"


def caught(actual, predicted, limit):
    high = actual >= HIGH
    alert = predicted >= limit
    return {
        "limit": limit,
        "high_hours": int(high.sum()),
        "caught": int((high & alert).sum()),
        "alerts": int(alert.sum()),
        "false_alerts": int((alert & ~high).sum()),
    }


def choose_limit(pipeline, X, y, wanted=0.95):
    """Highest alert limit that catches `wanted` of high-CO hours in time-ordered validation."""
    parts = []
    for fit, check in TimeSeriesSplit(5).split(X):
        model = clone(pipeline).fit(X.iloc[fit], y.iloc[fit])
        parts.append(pd.DataFrame({"a": y.iloc[check], "p": model.predict(X.iloc[check])}))
    checked = pd.concat(parts)
    predicted_when_high = checked.loc[checked["a"] >= HIGH, "p"]
    return round(float(predicted_when_high.quantile(1 - wanted)), 1)


def main(raw_path, out):
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    raw = pd.read_csv(raw_path, sep=";", decimal=",").dropna(axis=1, how="all").dropna(how="all")
    missing = (raw.drop(columns=["Date", "Time"]) == -200).mean().mul(100).sort_values()
    df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "air_quality.csv")
    print(f"raw rows {len(raw)}, prepared rows {len(df)}")
    print("missing %\n" + missing.round(1).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6))
    left.barh(missing.index, missing, color=[ORANGE if v > 10 else BLUE for v in missing])
    left.set(xlabel="Missing readings (%)", title="Missing readings in the raw file")
    hourly = df.groupby("Hour")[TARGET].mean()
    right.plot(hourly.index, hourly, color=BLUE, marker="o", markersize=4)
    right.set(xlabel="Hour of day", ylabel="Mean CO (mg/m³)", title="CO follows the traffic day")
    right.set(ylim=(0, None), xticks=range(0, 24, 4))
    fig.tight_layout()
    fig.savefig(out / "eda.png", dpi=200)
    print(f"hourly mean: lowest {hourly.min():.2f} at {hourly.idxmin()}:00")
    print(f"hourly mean: highest {hourly.max():.2f} at {hourly.idxmax()}:00")
    numbers = df.select_dtypes("number")
    print("correlation with CO\n" + numbers.corr()[TARGET].round(2).to_string())

    bundle = train("regression", df, target=TARGET, model="gradient_boosting")
    test = bundle["test"]
    features = usable_features(df, TARGET)
    before = df.loc[: test.index[0] - 1]
    limit = choose_limit(bundle["pipeline"], before[features].astype(float), before[TARGET])
    print("test period", df.loc[test.index[0], "DateTime"], "to", df["DateTime"].iloc[-1])
    print("within 0.5 mg/m3:", round((test["predicted"] - test["actual"]).abs().le(0.5).mean(), 3))
    for value in (HIGH, limit):
        print(caught(test["actual"], test["predicted"], value))

    missed = (test["actual"] >= HIGH) & (test["predicted"] < HIGH)
    fig, axis = plt.subplots(figsize=(6, 4))
    axis.scatter(test["actual"][~missed], test["predicted"][~missed], s=8, color=BLUE, alpha=0.4)
    axis.scatter(
        test["actual"][missed],
        test["predicted"][missed],
        s=12,
        color=ORANGE,
        label="High CO, predicted below 4",
    )
    axis.plot([0, 8], [0, 8], color=GREY, linewidth=1)
    axis.axhline(limit, color=GREY, linestyle="--", linewidth=1)
    axis.text(0.1, limit + 0.1, f"safer alert limit {limit}", color="#555555", fontsize=9)
    axis.set(xlabel="Measured CO (mg/m³)", ylabel="Predicted CO (mg/m³)", xlim=(0, 8), ylim=(0, 8))
    axis.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "peaks.png", dpi=200)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
