"""Turn the long panel into a supervised forecasting table.

For a target year T and forecast horizon h, the forecast is made at origin
year T-h, so only information up to T-h may be used:

    Lag_1 = rate in T-h, Lag_2 = rate in T-h-1, ...
    Diff_k = Lag_k - Lag_{k+1}   (recent momentum)

Two possible targets are stored:
    Target       = rate in T            (the level)
    Target_Change = rate in T - Lag_1   (the change from the last known value)

Predicting the change matters: unemployment is so persistent that a model
predicting the level mostly learns "copy Lag_1" and cannot beat the naive
forecast. Predicting the change forces the model to learn what moves rates.

Rolling_Mean / Rolling_Std / YoY_Change from the original notebook are not
used: they are exact functions of the lags and add no new information.
"""
from __future__ import annotations

import pandas as pd


def make_supervised(panel: pd.DataFrame, n_lags: int = 3, horizon: int = 1) -> pd.DataFrame:
    """Build lag/diff features for every (country, target year) with full history."""
    wide = panel.pivot(index="Code", columns="Year", values="Rate")
    names = panel.drop_duplicates("Code").set_index("Code")["Country"]

    frames = []
    for year in wide.columns:
        lag_years = [year - horizon - k for k in range(n_lags)]
        if any(y not in wide.columns for y in lag_years):
            continue
        block = pd.DataFrame({"Code": wide.index, "Year": year, "Target": wide[year].values})
        for k, ly in enumerate(lag_years, start=1):
            block[f"Lag_{k}"] = wide[ly].values
        frames.append(block)

    df = pd.concat(frames, ignore_index=True).dropna()
    for k in range(1, n_lags):
        df[f"Diff_{k}"] = df[f"Lag_{k}"] - df[f"Lag_{k + 1}"]
    df["Target_Change"] = df["Target"] - df["Lag_1"]
    df.insert(1, "Country", df["Code"].map(names))
    return df.sort_values(["Year", "Code"]).reset_index(drop=True)


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(("Lag_", "Diff_"))]
