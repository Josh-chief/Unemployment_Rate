"""Loading and cleaning the World Bank / ILO unemployment panel.

Design decisions (each one fixes a problem in the original notebook):

* Regional / income aggregates (World, Sub-Saharan Africa, IDA, ...) are
  removed. They are weighted averages of the country rows, so keeping them
  double-counts information and inflates the sample.
* The target is NEVER capped or winsorised. Capping 2020-2024 values changed
  the ground truth the models were scored against (e.g. South Africa 2024:
  33.2% -> 17.4%).
* Only interior gaps are interpolated (``limit_area="inside"``). Leading and
  trailing gaps stay missing instead of being back-filled with a flat line.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

# World Bank aggregate codes (regions, income groups, lending groups,
# demographic-dividend groups, etc.). These are not countries.
AGGREGATE_CODES = frozenset({
    "AFE", "AFW", "ARB", "CEB", "CSS", "EAP", "EAR", "EAS", "ECA", "ECS",
    "EMU", "EUU", "FCS", "HIC", "HPC", "IBD", "IBT", "IDA", "IDB", "IDX",
    "INX", "LAC", "LCN", "LDC", "LIC", "LMC", "LMY", "LTE", "MEA", "MIC",
    "MNA", "NAC", "OED", "OSS", "PRE", "PSS", "PST", "SAS", "SSA", "SSF",
    "SST", "TEA", "TEC", "TLA", "TMN", "TSA", "TSS", "UMC", "WLD",
})

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "Unemployment_Rate_Dataset.csv"


def load_wide(path: str | Path = DEFAULT_DATA_PATH, drop_aggregates: bool = True) -> pd.DataFrame:
    """Return the cleaned wide table: one row per country, one column per year."""
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    year_cols = [c for c in df.columns if c.isdigit()]

    df = df.dropna(subset=year_cols, how="all")
    if drop_aggregates:
        df = df[~df["Country Code"].isin(AGGREGATE_CODES)]

    df = df[["Country Name", "Country Code", *year_cols]].copy()
    df[year_cols] = df[year_cols].interpolate(axis=1, limit_area="inside")
    return df.reset_index(drop=True)


def load_panel(path: str | Path = DEFAULT_DATA_PATH, drop_aggregates: bool = True) -> pd.DataFrame:
    """Return a long panel with columns Country, Code, Year, Rate (no NaNs)."""
    wide = load_wide(path, drop_aggregates)
    long = wide.melt(
        id_vars=["Country Name", "Country Code"], var_name="Year", value_name="Rate"
    ).rename(columns={"Country Name": "Country", "Country Code": "Code"})
    long["Year"] = long["Year"].astype(int)
    long = long.dropna(subset=["Rate"])
    return long.sort_values(["Code", "Year"]).reset_index(drop=True)
