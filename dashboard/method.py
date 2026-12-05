import pandas as pd
import streamlit as st

from dashboard.common import (REPO_URL, callout, footer, load_panel, require_data, section)

res = require_data()
d, f, split, hp = res["data"], res["features"], res["split"], res["hyperparameters"]
panel = load_panel()

section("Method", "How the notebook builds and tests the models",
        "The notebook follows CRISP-DM. Each card below shows one phase and the numbers it "
        "produced, recomputed from the dataset and the saved models.")


def card(col, k, t, big, desc):
    col.markdown(f'<div class="step"><div class="k">{k}</div><div class="t">{t}</div>'
                 f'<div class="big">{big}</div><div class="d">{desc}</div></div>',
                 unsafe_allow_html=True)


r1 = st.columns(3, gap="medium")
card(r1[0], "1 · Data understanding", "World Bank / ILO panel",
     f"{d['raw_rows']} rows × {d['n_years']} years",
     f"Indicator {res['source']['indicator']}, {d['year_first']}–{d['year_last']}. "
     f"{d['missing_cells']:,} of {d['total_cells']:,} cells are missing ({d['missing_pct']:.1f}%): "
     f"{d['rows_all_missing']} rows have no data at all, {d['rows_partial_missing']} have gaps and "
     f"{d['rows_complete']} are complete.")
card(r1[1], "2 · Data preparation", "Clean, fill, cap",
     f"{d['rows_after_drop']} series kept",
     f"Empty rows dropped; remaining gaps filled by linear interpolation along time. Isolation "
     f"Forest flags {d['outliers_detected']} outlier series, then every year is capped at its 5th "
     f"and 95th percentiles ({d['cells_capped']:,} values, {d['cells_capped_pct']:.1f}%).")
card(r1[2], "3 · Feature engineering", "Lags and summaries",
     f"{f['n_features']} features",
     f"{f['n_lag']} lags of the rate, a {f['n_lag']}-year rolling mean and standard deviation, the "
     f"latest year-over-year change, and {f['n_country_dummies']} one-hot country indicators. "
     f"{f['engineered_shape'][0]:,} country-years from {f['engineered_years'][0]} to "
     f"{f['engineered_years'][1]}.")
st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
r2 = st.columns(3, gap="medium")
card(r2[0], "4 · Temporal split", "No look-ahead",
     f"{split['train_n']:,} / {split['test_n']:,}",
     f"Train on {split['train_years'][0]}–{split['train_years'][1]}, test on "
     f"{split['test_years'][0]}–{split['test_years'][1]}. The scaler is fitted on training data "
     f"only. MASE scale Q = {split['Q']:.4f} pp (naive error in training).")
card(r2[1], "5 · Modelling", "Four learners and a stack",
     "5 models",
     "Elastic Net (grid search), Random Forest and XGBoost (randomised search), SVR with an RBF "
     "kernel (grid search), each tuned with 5-fold cross-validation. A Ridge meta-learner "
     "combines their out-of-fold predictions.")
card(r2[2], "6 · Evaluation", "Held-out test years",
     "5 metrics",
     "RMSE, MAE, R², MAPE and MASE, computed on the held-out test years. This site adds the naive forecast (previous year's "
     "rate) on the same rows as a reference point.")

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
left, right = st.columns([1.2, 1], gap="large")
with left:
    section("Details", "Tuned hyperparameters")
    show_hp = {
        "Elastic Net": f"α = {hp['Elastic Net']['alpha']:g}, L1 ratio = {hp['Elastic Net']['l1_ratio']:g}",
        "Random Forest": ", ".join(f"{k} = {v}" for k, v in hp["Random Forest"].items()),
        "XGBoost": ", ".join(f"{k} = {v}" for k, v in hp["XGBoost"].items()),
        "SVR (RBF)": ", ".join(f"{k} = {v}" for k, v in hp["SVR (RBF)"].items()),
        "Stacked Ensemble": f"Ridge meta-learner, α = {hp['Stacked Ensemble']['alpha']:g}",
    }
    st.markdown("\n".join(f"- **{k}:** {v}" for k, v in show_hp.items()))
    st.markdown(f"**Outlier series flagged by Isolation Forest ({d['outliers_detected']})**")
    st.markdown(" ".join(f'<span class="chip">{n}</span>' for n in d["outlier_names"]),
                unsafe_allow_html=True)

with right:
    section("Read with care", "Limitations of this design")
    latest = d["year_last"]
    cap = panel[panel["Year"] == latest].assign(gap=lambda x: x["Rate"] - x["Rate (capped)"])
    ex = cap.loc[cap["gap"].idxmax()]
    agg = d["n_aggregates"]
    callout(
        f"<b>Capping changes the ground truth.</b> The target is capped too, so models are scored "
        f"against capped values. For example, {ex['Country']}'s {latest} rate of "
        f"{ex['Rate']:.1f}% becomes {ex['Rate (capped)']:.1f}%.", tone="warn")
    callout(
        f"<b>Aggregates are treated as countries.</b> {agg} of the {d['rows_after_drop']} series are "
        "regional or income-group averages (e.g. World, Sub-Saharan Africa), which repeat "
        "information already in the country rows.", tone="warn")
    callout(
        f"<b>One test window.</b> All results come from {split['test_years'][0]}–"
        f"{split['test_years'][1]}, a period dominated by COVID-19 and the recovery.", tone="warn")
    callout(
        "A follow-up study in the same repository addresses these points: it removes capping and "
        "aggregates and uses a 15-year rolling-origin backtest. It also finds that no model "
        f"significantly beats the naive forecast. <a href='{REPO_URL}#readme'>Read the "
        "follow-up results →</a>")

footer(res)
