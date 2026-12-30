"""Turn the raw UCI Air Quality file into data/air_quality.csv.

python scripts/prepare_air_quality.py path/to/AirQualityUCI.csv
Source: https://archive.ics.uci.edu/dataset/360/air+quality (CC BY 4.0)
"""

import sys
from pathlib import Path

import pandas as pd

TARGET = "CO(GT)"
SENSORS = ["PT08.S1(CO)", "PT08.S2(NMHC)", "PT08.S3(NOx)", "PT08.S4(NO2)", "PT08.S5(O3)"]
WEATHER = ["T", "RH", "AH"]


def prepare(path):
    raw = pd.read_csv(path, sep=";", decimal=",").dropna(axis=1, how="all").dropna(how="all")
    raw = raw.replace(-200, float("nan"))  # the file stores missing readings as -200
    when = pd.to_datetime(raw["Date"] + " " + raw["Time"], format="%d/%m/%Y %H.%M.%S")
    # The other reference-analyser columns (C6H6, NOx, NO2, NMHC) are left out: a station
    # with only the low-cost sensors would not have them when it needs a prediction.
    df = raw[SENSORS + WEATHER].assign(Hour=when.dt.hour, **{TARGET: raw[TARGET]})
    df.insert(0, "DateTime", when)
    return df.dropna(subset=[*SENSORS, TARGET]).sort_values("DateTime")


if __name__ == "__main__":
    out = Path(__file__).resolve().parent.parent / "data" / "air_quality.csv"
    df = prepare(sys.argv[1])
    df.to_csv(out, index=False)
    print(f"Wrote {len(df)} rows to {out}")
