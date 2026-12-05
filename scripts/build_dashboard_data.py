"""Rebuild every number the dashboard shows, straight from the notebook's pipeline.

The dashboard (app.py) must not carry hard-coded results. Instead this script
re-runs the data preparation of ``Unemployment_Rates.ipynb`` step by step,
loads the models the notebook saved (``*.joblib``), predicts the notebook's
2020-2024 test set and writes:

    dashboard_data/notebook_results.json   all figures shown on the site
    dashboard_data/test_predictions.csv    one row per test country-year
    dashboard_data/panel.csv               the series used by the explorer

Run it after re-running the notebook, then run ``scripts/verify_dashboard.py``.

    python scripts/build_dashboard_data.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (mean_absolute_error, mean_absolute_percentage_error,
                             mean_squared_error, r2_score)
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dashboard_data"
sys.path.insert(0, str(ROOT / "src"))
from unemployment.data import AGGREGATE_CODES  # noqa: E402

RANDOM_STATE = 42          # notebook cell 9
LAG_YEARS = 3              # notebook cell 31
SPLIT_YEAR = 2020          # notebook cell 35
MODEL_FILES = {            # notebook cell 71 (models_to_save)
    "Elastic Net": "elastic_net_best.joblib",
    "Random Forest": "random_forest_best.joblib",
    "XGBoost": "xgboost_best.joblib",
    "SVR (RBF)": "svr_best.joblib",
}
META_KEYS = {"Elastic Net": "ElasticNet", "Random Forest": "RandomForest",
             "XGBoost": "XGBoost", "SVR (RBF)": "SVR"}  # notebook cell 48

# World Bank regions (country -> region). Aggregates are flagged separately.
REGIONS = {
    "East Asia & Pacific": [
        "American Samoa", "Australia", "Brunei Darussalam", "Cambodia", "China", "Fiji",
        "French Polynesia", "Guam", "Hong Kong SAR, China", "Indonesia", "Japan", "Kiribati",
        "Korea, Rep.", "Korea, Dem. People's Rep.", "Lao PDR", "Macao SAR, China", "Malaysia",
        "Marshall Islands", "Micronesia, Fed. Sts.", "Mongolia", "Myanmar", "Nauru",
        "New Caledonia", "New Zealand", "Northern Mariana Islands", "Palau", "Papua New Guinea",
        "Philippines", "Samoa", "Singapore", "Solomon Islands", "Taiwan, China", "Thailand",
        "Timor-Leste", "Tonga", "Tuvalu", "Vanuatu", "Viet Nam"],
    "Europe & Central Asia": [
        "Albania", "Andorra", "Armenia", "Austria", "Azerbaijan", "Belarus", "Belgium",
        "Bosnia and Herzegovina", "Bulgaria", "Channel Islands", "Croatia", "Cyprus", "Czechia",
        "Denmark", "Estonia", "Faroe Islands", "Finland", "France", "Georgia", "Germany",
        "Gibraltar", "Greece", "Greenland", "Hungary", "Iceland", "Ireland", "Isle of Man",
        "Italy", "Kazakhstan", "Kosovo", "Kyrgyz Republic", "Latvia", "Liechtenstein",
        "Lithuania", "Luxembourg", "Moldova", "Monaco", "Montenegro", "Netherlands",
        "North Macedonia", "Norway", "Poland", "Portugal", "Romania", "Russian Federation",
        "San Marino", "Serbia", "Slovak Republic", "Slovenia", "Spain", "Sweden",
        "Switzerland", "Tajikistan", "Turkmenistan", "Turkiye", "Türkiye", "Ukraine",
        "United Kingdom", "Uzbekistan"],
    "Latin America & Caribbean": [
        "Antigua and Barbuda", "Argentina", "Aruba", "Bahamas, The", "Barbados", "Belize",
        "Bolivia", "Brazil", "British Virgin Islands", "Cayman Islands", "Chile", "Colombia",
        "Costa Rica", "Cuba", "Curacao", "Dominica", "Dominican Republic", "Ecuador",
        "El Salvador", "Grenada", "Guatemala", "Guyana", "Haiti", "Honduras", "Jamaica",
        "Mexico", "Nicaragua", "Panama", "Paraguay", "Peru", "Puerto Rico",
        "Puerto Rico (US)", "Sint Maarten (Dutch part)", "St. Kitts and Nevis", "St. Lucia",
        "St. Martin (French part)", "St. Vincent and the Grenadines", "Suriname",
        "Trinidad and Tobago", "Turks and Caicos Islands", "Uruguay", "Venezuela, RB",
        "Virgin Islands (U.S.)"],
    "Middle East & North Africa": [
        "Algeria", "Bahrain", "Djibouti", "Egypt, Arab Rep.", "Iran, Islamic Rep.", "Iraq",
        "Israel", "Jordan", "Kuwait", "Lebanon", "Libya", "Malta", "Morocco", "Oman", "Qatar",
        "Saudi Arabia", "Syrian Arab Republic", "Tunisia", "United Arab Emirates",
        "West Bank and Gaza", "Yemen, Rep."],
    "North America": ["Bermuda", "Canada", "United States"],
    "South Asia": ["Afghanistan", "Bangladesh", "Bhutan", "India", "Maldives", "Nepal",
                   "Pakistan", "Sri Lanka"],
    "Sub-Saharan Africa": [
        "Angola", "Benin", "Botswana", "Burkina Faso", "Burundi", "Cabo Verde", "Cameroon",
        "Central African Republic", "Chad", "Comoros", "Congo, Dem. Rep.", "Congo, Rep.",
        "Cote d'Ivoire", "Côte d'Ivoire", "Equatorial Guinea", "Eritrea", "Eswatini",
        "Ethiopia", "Gabon", "Gambia, The", "Ghana", "Guinea", "Guinea-Bissau", "Kenya",
        "Lesotho", "Liberia", "Madagascar", "Malawi", "Mali", "Mauritania", "Mauritius",
        "Mozambique", "Namibia", "Niger", "Nigeria", "Rwanda", "Sao Tome and Principe",
        "São Tomé and Principe", "Senegal", "Seychelles", "Sierra Leone", "Somalia",
        "Somalia, Fed. Rep.", "South Africa", "South Sudan", "Sudan", "Tanzania", "Togo",
        "Uganda", "Zambia", "Zimbabwe"],
}
COUNTRY_REGION = {c: r for r, cs in REGIONS.items() for c in cs}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metrics(y_true, y_pred, Q):
    """Notebook cell 38, evaluate_model()."""
    mae = mean_absolute_error(y_true, y_pred)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mae),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE (%)": float(mean_absolute_percentage_error(y_true, y_pred) * 100),
        "MASE": float(mae / Q),
    }


def create_enhanced_features(df, year_cols, lag_years=3):
    """Notebook cell 31, create_enhanced_features() (same row order and values)."""
    int_years = sorted(int(y) for y in year_cols)
    records = []
    for _, row in df.iterrows():
        for year in range(int_years[0] + lag_years, int_years[-1] + 1):
            target = row.get(str(year), np.nan)
            if pd.isna(target):
                continue
            lags = [row.get(str(year - k), np.nan) for k in range(1, lag_years + 1)]
            if any(pd.isna(v) for v in lags):
                continue
            rec = {"Country Name": row["Country Name"], "Country Code": row["Country Code"],
                   "Year": year, "Target": target}
            for i, v in enumerate(lags, 1):
                rec[f"Lag_{i}"] = v
            rec["Rolling_Mean"] = np.mean(lags)
            rec["Rolling_Std"] = np.std(lags)
            rec["YoY_Change"] = lags[0] - lags[1]
            records.append(rec)
    return pd.DataFrame(records)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    data_path = ROOT / "Unemployment_Rate_Dataset.csv"

    # ---------- Cells 12-15: load and profile ----------
    df_raw = pd.read_csv(data_path)
    year_cols = [c for c in df_raw.columns if c.isdigit()]
    missing_per_row = df_raw[year_cols].isnull().sum(axis=1)
    total_cells = int(df_raw[year_cols].size)
    missing_cells = int(df_raw[year_cols].isnull().sum().sum())
    all_missing = df_raw[missing_per_row == len(year_cols)]
    partial = df_raw[(missing_per_row > 0) & (missing_per_row < len(year_cols))]
    complete = df_raw[missing_per_row == 0]

    # ---------- Cells 18-21: missing data ----------
    df_clean = df_raw.dropna(subset=year_cols, how="all").copy()
    rows_after_drop = len(df_clean)
    df_interp = df_clean.copy()
    df_interp[year_cols] = df_interp[year_cols].interpolate(method="linear", axis=1,
                                                            limit_direction="both")
    remaining_missing = int(df_interp[year_cols].isnull().sum().sum())
    df_interp = df_interp.drop(columns=["Indicator Name", "Indicator Code"])

    # ---------- Cell 23: Isolation Forest + 5th/95th percentile capping ----------
    scaled = StandardScaler().fit_transform(df_interp[year_cols])
    labels = IsolationForest(contamination=0.05, random_state=RANDOM_STATE).fit_predict(scaled)
    outlier_names = df_interp.loc[labels == -1, "Country Name"].tolist()

    df_capped = df_interp.copy()
    cap_bounds = {}
    for col in year_cols:
        lo, hi = df_capped[col].quantile(0.05), df_capped[col].quantile(0.95)
        cap_bounds[col] = (float(lo), float(hi))
        df_capped[col] = df_capped[col].clip(lower=lo, upper=hi)
    n_cells_capped = int((df_capped[year_cols] != df_interp[year_cols]).sum().sum())
    post_cap = df_capped[["1991", "2000", "2010", "2020", "2024"]].describe().round(2)

    # ---------- Cell 25: global trend (on the capped panel, as in the notebook) ----------
    long_cap = df_capped.melt(id_vars=["Country Name", "Country Code"], value_vars=year_cols,
                              var_name="Year", value_name="Rate")
    long_cap["Year"] = long_cap["Year"].astype(int)
    yearly = long_cap.groupby("Year")["Rate"].agg(["mean", "median", "std"])

    # ---------- Cells 31-35: features, encoding, split ----------
    lagged = create_enhanced_features(df_capped, year_cols, LAG_YEARS)
    feat_shape = list(lagged.shape)
    feat_years = [int(lagged["Year"].min()), int(lagged["Year"].max())]
    lagged = pd.get_dummies(lagged, columns=["Country Code"], prefix="Country")
    feature_cols = [c for c in lagged.columns if c.startswith("Lag_") or c.startswith("Country_")
                    or c in ("Rolling_Mean", "Rolling_Std", "YoY_Change")]
    saved_cols = json.loads((ROOT / "feature_columns.json").read_text())
    if saved_cols != feature_cols:
        raise SystemExit("feature_columns.json does not match the rebuilt features; "
                         "re-run the notebook before building the dashboard data.")

    train = lagged[lagged["Year"] < SPLIT_YEAR]
    test = lagged[lagged["Year"] >= SPLIT_YEAR]
    X_test, y_test = test[feature_cols], test["Target"]

    # ---------- Cell 36: MASE scale Q ----------
    ts = train.sort_values(["Country Name", "Year"]).copy()
    ts["naive"] = ts.groupby("Country Name")["Target"].shift(1)
    ts = ts.dropna(subset=["Target", "naive"])
    Q = float(np.abs(ts["Target"] - ts["naive"]).mean())

    # ---------- Cells 40-49: load the saved models and predict the test set ----------
    models = {name: joblib.load(ROOT / f) for name, f in MODEL_FILES.items()}
    preds = {name: m.predict(X_test) for name, m in models.items()}
    meta = joblib.load(ROOT / "meta_learner_ridge.joblib")
    meta_X = pd.DataFrame({META_KEYS[n]: preds[n] for n in MODEL_FILES}, index=X_test.index)
    meta_X = meta_X[list(meta.feature_names_in_)]
    preds["Stacked Ensemble"] = meta.predict(meta_X)
    # The naive (last value) forecast on the same rows: Lag_1 is the previous year's rate.
    preds["Naive (last value)"] = test["Lag_1"].to_numpy()

    model_names = ["Stacked Ensemble", "Elastic Net", "XGBoost", "Random Forest", "SVR (RBF)"]
    leaderboard = []
    for name in model_names + ["Naive (last value)"]:
        row = {"Model": name, **metrics(y_test, preds[name], Q)}
        row["Is baseline"] = name.startswith("Naive")
        leaderboard.append(row)

    naive_mae_test = float(mean_absolute_error(y_test, preds["Naive (last value)"]))
    naive_rmse_test = float(np.sqrt(mean_squared_error(y_test, preds["Naive (last value)"])))
    for row in leaderboard:
        row["Skill vs naive (%)"] = 100 * (1 - row["RMSE"] / naive_rmse_test)
        row["MASE (test naive)"] = row["MAE"] / naive_mae_test

    # Per-year RMSE on the test set
    by_year = []
    for yr in sorted(test["Year"].unique()):
        mask = (test["Year"] == yr).to_numpy()
        for name in model_names + ["Naive (last value)"]:
            by_year.append({"Year": int(yr), "Model": name,
                            "RMSE": float(np.sqrt(mean_squared_error(y_test[mask],
                                                                     preds[name][mask]))),
                            "MAE": float(mean_absolute_error(y_test[mask], preds[name][mask])),
                            "n": int(mask.sum())})

    # ---------- Hyperparameters, meta weights, feature importance ----------
    def params(name, step, keys):
        p = models[name].named_steps[step].get_params()
        return {k: (p[k] if not isinstance(p[k], (np.floating,)) else float(p[k])) for k in keys}

    hyper = {
        "Elastic Net": params("Elastic Net", "elasticnet", ["alpha", "l1_ratio"]),
        "Random Forest": params("Random Forest", "rf", ["n_estimators", "max_depth",
                                                        "min_samples_split", "min_samples_leaf",
                                                        "max_features"]),
        "XGBoost": params("XGBoost", "xgb", ["n_estimators", "learning_rate", "max_depth",
                                             "min_child_weight", "subsample", "colsample_bytree",
                                             "reg_alpha", "reg_lambda"]),
        "SVR (RBF)": params("SVR (RBF)", "svr", ["C", "epsilon", "gamma"]),
        "Stacked Ensemble": {"meta_learner": "Ridge", "alpha": float(meta.alpha)},
    }
    meta_weights = {k: float(v) for k, v in zip(meta.feature_names_in_, meta.coef_)}
    meta_weights["Intercept"] = float(meta.intercept_)

    rf = models["Random Forest"].named_steps["rf"]
    rf_imp = (pd.DataFrame({"Feature": feature_cols, "Importance": rf.feature_importances_})
              .sort_values("Importance", ascending=False))
    non_country_share = float(rf_imp[~rf_imp["Feature"].str.startswith("Country_")]
                              ["Importance"].sum())

    shap_top = None
    try:  # Notebook cell 59: TreeExplainer on 500 test rows sampled with random_state=42
        import shap
        X_shap = X_test.sample(min(500, len(X_test)), random_state=RANDOM_STATE)
        sv = shap.TreeExplainer(models["XGBoost"].named_steps["xgb"]).shap_values(X_shap)
        shap_top = (pd.DataFrame({"Feature": feature_cols, "Mean |SHAP|": np.abs(sv).mean(axis=0)})
                    .sort_values("Mean |SHAP|", ascending=False).head(15))
    except Exception as exc:  # shap is optional for the site
        print(f"SHAP skipped: {exc}")

    # ---------- Outputs ----------
    pred_df = test[["Country Name", "Year", "Target", "Lag_1"]].copy()
    code_cols = [c for c in test.columns if c.startswith("Country_")]
    pred_df.insert(1, "Country Code",
                   test[code_cols].idxmax(axis=1).str.replace("Country_", "", regex=False))
    pred_df = pred_df.rename(columns={"Target": "Actual (capped)", "Lag_1": "Naive (last value)"})
    for name in model_names:
        pred_df[name] = preds[name]
    pred_df = pred_df.rename(columns={"Country Name": "Country"})
    pred_df.round(6).to_csv(OUT / "test_predictions.csv", index=False)

    # Panel for the explorer: interpolated values with and without the notebook's capping
    raw_long = df_interp.melt(id_vars=["Country Name", "Country Code"], value_vars=year_cols,
                              var_name="Year", value_name="Rate")
    raw_long["Year"] = raw_long["Year"].astype(int)
    panel = raw_long.merge(long_cap.rename(columns={"Rate": "Rate (capped)"}),
                           on=["Country Name", "Country Code", "Year"])
    observed = df_raw.melt(id_vars=["Country Code"], value_vars=year_cols, var_name="Year",
                           value_name="obs")
    observed["Year"] = observed["Year"].astype(int)
    panel = panel.merge(observed, on=["Country Code", "Year"], how="left")
    panel["Interpolated"] = panel["obs"].isna()
    panel = panel.drop(columns="obs")
    panel["Type"] = np.where(panel["Country Code"].isin(AGGREGATE_CODES), "Aggregate", "Country")
    panel["Region"] = panel["Country Name"].map(COUNTRY_REGION)
    panel.loc[panel["Type"] == "Aggregate", "Region"] = "Aggregates & groups"
    unmapped = sorted(panel.loc[panel["Region"].isna(), "Country Name"].unique())
    panel["Region"] = panel["Region"].fillna("Other")
    panel = panel.rename(columns={"Country Name": "Country", "Country Code": "Code"})
    panel.round(4).to_csv(OUT / "panel.csv", index=False)

    n_countries = int((panel.drop_duplicates("Code")["Type"] == "Country").sum())
    latest = int(year_cols[-1])

    results = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "notebook": "Unemployment_Rates.ipynb",
            "dataset": data_path.name,
            "dataset_sha256": sha256(data_path),
            "model_summary_csv": "model_comparison_summary.csv",
            "model_files_sha256": {f: sha256(ROOT / f) for f in
                                   [*MODEL_FILES.values(), "meta_learner_ridge.joblib"]},
            "indicator": "SL.UEM.TOTL.ZS",
        },
        "data": {
            "raw_rows": int(df_raw.shape[0]),
            "raw_cols": int(df_raw.shape[1]),
            "year_first": int(year_cols[0]),
            "year_last": latest,
            "n_years": len(year_cols),
            "missing_cells": missing_cells,
            "total_cells": total_cells,
            "missing_pct": 100 * missing_cells / total_cells,
            "rows_all_missing": int(len(all_missing)),
            "rows_partial_missing": int(len(partial)),
            "rows_complete": int(len(complete)),
            "all_missing_names": sorted(all_missing["Country Name"].tolist()),
            "rows_after_drop": rows_after_drop,
            "remaining_missing_after_interp": remaining_missing,
            "n_countries": n_countries,
            "n_aggregates": rows_after_drop - n_countries,
            "unmapped_region": unmapped,
            "outliers_detected": len(outlier_names),
            "outlier_names": outlier_names,
            "cells_capped": n_cells_capped,
            "cells_capped_pct": 100 * n_cells_capped / (rows_after_drop * len(year_cols)),
            "cap_bounds_latest": cap_bounds[str(latest)],
            "post_cap_describe": {c: post_cap[c].to_dict() for c in post_cap.columns},
        },
        "global_trend": [{"Year": int(y), "Mean": float(r["mean"]), "Median": float(r["median"]),
                          "Std": float(r["std"])} for y, r in yearly.iterrows()],
        "features": {
            "engineered_shape": feat_shape,
            "engineered_years": feat_years,
            "n_features": len(feature_cols),
            "n_lag": sum(c.startswith("Lag_") for c in feature_cols),
            "n_rolling": sum(c.startswith("Rolling") for c in feature_cols),
            "n_yoy": sum(c.startswith("YoY") for c in feature_cols),
            "n_country_dummies": sum(c.startswith("Country_") for c in feature_cols),
        },
        "split": {
            "split_year": SPLIT_YEAR,
            "train_n": int(len(train)), "test_n": int(len(test)),
            "train_years": [int(train["Year"].min()), int(train["Year"].max())],
            "test_years": [int(test["Year"].min()), int(test["Year"].max())],
            "Q": Q,
            "naive_mae_test": naive_mae_test,
            "naive_rmse_test": naive_rmse_test,
        },
        "leaderboard": leaderboard,
        "by_year": by_year,
        "hyperparameters": hyper,
        "meta_weights": meta_weights,
        "rf_importance_top": rf_imp.head(15).to_dict("records"),
        "rf_importance_non_country_share": non_country_share,
        "shap_top": None if shap_top is None else shap_top.to_dict("records"),
    }
    (OUT / "notebook_results.json").write_text(json.dumps(results, indent=2, default=str),
                                               encoding="utf-8")

    print(f"Wrote {OUT.relative_to(ROOT)}/ (notebook_results.json, test_predictions.csv, panel.csv)")
    print(pd.DataFrame(leaderboard).drop(columns="Is baseline").to_string(index=False))
    if unmapped:
        print(f"Countries without a region: {unmapped}")


if __name__ == "__main__":
    main()
