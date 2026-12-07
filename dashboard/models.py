import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import (MODEL_ORDER, NAIVE, SERIES, callout, footer, leaderboard,
                              load_panel, load_predictions, model_colors, models_only, naive_row,
                              require_data, section, show, style_fig, theme_color)

res = require_data()
split = res["split"]
lb = leaderboard(res)
m = models_only(res)
nv = naive_row(res)
preds = load_predictions()
colors = model_colors()

section("Evaluation", "How the models performed",
        f"Trained on {split['train_years'][0]}–{split['train_years'][1]} "
        f"({split['train_n']:,} country-years), tested on {split['test_years'][0]}–"
        f"{split['test_years'][1]} ({split['test_n']:,} country-years). Errors are in percentage "
        "points of the labour force.")

# ---------------------------------------------------------------- leaderboard
table = pd.concat([m, lb[lb["Is baseline"]]], ignore_index=True)
table["Model"] = table["Model"].replace({NAIVE: "Naive: last year's value (baseline)"})
table = table[["Model", "RMSE", "MAE", "R2", "MAPE (%)", "MASE", "Skill vs naive (%)"]]
st.dataframe(
    table, hide_index=True,
    column_config={
        "Model": st.column_config.TextColumn("Model", width="medium"),
        "RMSE": st.column_config.NumberColumn("RMSE ↓", format="%.4f"),
        "MAE": st.column_config.NumberColumn("MAE ↓", format="%.4f"),
        "R2": st.column_config.NumberColumn("R² ↑", format="%.4f"),
        "MAPE (%)": st.column_config.NumberColumn("MAPE % ↓", format="%.2f"),
        "MASE": st.column_config.NumberColumn("MASE ↓", format="%.4f",
                                              help="Test MAE divided by the in-sample naive MAE "
                                                   f"(Q = {split['Q']:.4f}), as in the notebook."),
        "Skill vs naive (%)": st.column_config.NumberColumn(
            "RMSE skill vs naive", format="%+.1f%%",
            help="1 − RMSE(model) / RMSE(naive). Positive means better than the naive forecast."),
    },
)
beaten = (m["RMSE"] > nv["RMSE"]).all()
callout(
    f"The five model rows match <code>model_comparison_summary.csv</code> from the notebook. "
    f"The baseline row is added here using the same test rows and metric code: it predicts each "
    f"country's previous-year rate. "
    + (f"<b>Its RMSE is lower than every model's</b> and its R² is {nv['R2']:.3f}, so the models' "
       f"R² of {m['R2'].iloc[0]:.3f} reflects how persistent unemployment is rather than skill "
       "learned beyond last year's value."
       if beaten else ""),
    tone="warn" if beaten else "info",
)

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- bars + by year
left, right = st.columns(2, gap="large")
with left:
    section("Overall", "Test RMSE by model")
    bars = pd.concat([m, lb[lb["Is baseline"]]]).sort_values("RMSE", ascending=False)
    fig = go.Figure(go.Bar(
        x=bars["RMSE"], y=bars["Model"], orientation="h",
        marker=dict(color=[colors[x] for x in bars["Model"]], cornerradius=4),
        text=[f"{v:.3f}" for v in bars["RMSE"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme_color("ink_2"), size=12),
        hovertemplate="<b>%{y}</b><br>RMSE %{x:.4f}<extra></extra>"))
    fig.add_vline(x=nv["RMSE"], line=dict(color=theme_color("baseline"), width=1))
    fig.add_annotation(x=nv["RMSE"], y=1, yref="paper", text="naive", showarrow=False,
                       xanchor="left", xshift=4, yanchor="bottom",
                       font=dict(size=11, color=theme_color("ink_2")))
    style_fig(fig, height=360, x_title="RMSE (pp, lower is better)", legend=False)
    fig.update_layout(bargap=0.35, margin=dict(r=56, t=24))
    fig.update_xaxes(showgrid=True, gridcolor=theme_color("grid"))
    show(fig, key="bars")

with right:
    section("By year", "RMSE in each test year")
    by = pd.DataFrame(res["by_year"])
    hide_svr = st.toggle("Hide SVR (much larger errors)", value=True)
    fig = go.Figure()
    for name in MODEL_ORDER + [NAIVE]:
        if hide_svr and name == "SVR (RBF)":
            continue
        s = by[by["Model"] == name]
        fig.add_trace(go.Scatter(
            x=s["Year"], y=s["RMSE"], name=name, mode="lines+markers",
            line=dict(color=colors[name], width=3 if name == NAIVE else 2),
            marker=dict(size=8, line=dict(color="white", width=2)),
            hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>"))
    style_fig(fig, height=360, y_title="RMSE (pp)")
    fig.update_layout(hovermode="x unified")
    fig.update_xaxes(dtick=1)
    show(fig, key="byyear")

with st.expander("Table view: RMSE by year"):
    st.dataframe(by.pivot(index="Year", columns="Model", values="RMSE")[MODEL_ORDER + [NAIVE]]
                 .round(4))

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- actual vs predicted
section("Accuracy", "Actual against predicted",
        "Each dot is one country-year in the test set. Dots on the diagonal are perfect forecasts.")
choice = st.segmented_control("Model", MODEL_ORDER + [NAIVE], default=MODEL_ORDER[0],
                              key="avp") or MODEL_ORDER[0]
y, p = preds["Actual (capped)"], preds[choice]
resid = y - p
sc, stats = st.columns([2.2, 1], gap="large")
with sc:
    lo, hi = float(min(y.min(), p.min())), float(max(y.max(), p.max()))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect forecast",
                             line=dict(color=theme_color("axis"), width=1), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=y, y=p, mode="markers", name=choice,
        marker=dict(color=colors[choice], size=8, opacity=0.55,
                    line=dict(color="white", width=1)),
        customdata=preds[["Country", "Year"]].to_numpy(),
        hovertemplate=("<b>%{customdata[0]}</b> %{customdata[1]}<br>actual %{x:.2f}% · "
                       "predicted %{y:.2f}%<extra></extra>")))
    style_fig(fig, height=430, x_title="Actual rate (%)", y_title="Predicted rate (%)")
    fig.update_xaxes(showgrid=True, gridcolor=theme_color("grid"))
    show(fig, key="avp_fig")
with stats:
    row = lb[lb["Model"] == choice].iloc[0]
    st.metric("RMSE", f"{row['RMSE']:.3f} pp")
    st.metric("R²", f"{row['R2']:.3f}")
    st.metric("Mean residual (actual − predicted)", f"{resid.mean():+.3f} pp",
              help="Close to zero means no systematic over- or under-prediction.")
    st.metric("Residual standard deviation", f"{resid.std(ddof=0):.3f} pp")
    big = preds.assign(err=resid.abs()).nlargest(3, "err")
    st.caption("Largest misses: " + "; ".join(
        f"{r.Country} {r.Year} ({r.err:.1f} pp)" for r in big.itertuples()))

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- country drill-down
section("Drill-down", "Forecasts for one country")
panel = load_panel()
countries = sorted(preds["Country"].unique())
d1, d2 = st.columns([1, 2], gap="medium")
country = d1.selectbox("Country", countries, index=countries.index("Kenya") if "Kenya" in countries else 0)
picked = d2.multiselect("Models", MODEL_ORDER + [NAIVE], default=["Stacked Ensemble", NAIVE],
                        max_selections=6)
hist = panel[(panel["Country"] == country) & (panel["Year"] >= 2010)].sort_values("Year")
cp = preds[preds["Country"] == country].sort_values("Year")
fig = go.Figure()
fig.add_trace(go.Scatter(x=hist["Year"], y=hist["Rate (capped)"], name="Actual (model input)",
                         mode="lines+markers", line=dict(color=theme_color("ink"), width=2.5),
                         marker=dict(size=7), hovertemplate="Actual %{y:.2f}%<extra></extra>"))
if (hist["Rate"] - hist["Rate (capped)"]).abs().max() > 1e-6:
    fig.add_trace(go.Scatter(x=hist["Year"], y=hist["Rate"], name="Reported (before capping)",
                             mode="lines", line=dict(color=theme_color("ink_2"), width=1.5),
                             hovertemplate="Reported %{y:.2f}%<extra></extra>"))
for name in picked:
    fig.add_trace(go.Scatter(x=cp["Year"], y=cp[name], name=name, mode="lines+markers",
                             line=dict(color=colors[name], width=2),
                             marker=dict(size=8, line=dict(color="white", width=2)),
                             hovertemplate=f"{name} %{{y:.2f}}%<extra></extra>"))
fig.add_vrect(x0=split["test_years"][0] - 0.5, x1=split["test_years"][1] + 0.5,
              fillcolor=theme_color("wash"), line_width=0, layer="below")
fig.add_annotation(x=split["test_years"][0] - 0.5, y=1, yref="paper", text="test period",
                   showarrow=False, xanchor="left", xshift=4, yanchor="top",
                   font=dict(size=11, color=theme_color("ink_2")))
style_fig(fig, height=400, y_title="Unemployment rate (%)")
fig.update_layout(hovermode="x unified")
show(fig, key="drill")
err = cp[["Year", "Actual (capped)"] + picked].copy()
for name in picked:
    err[f"{name} error"] = err[name] - err["Actual (capped)"]
with st.expander("Table view"):
    st.dataframe(err.round(3), hide_index=True)
if (hist["Rate"] - hist["Rate (capped)"]).abs().max() > 1e-6:
    st.caption(f"{country}'s reported rate lies outside the notebook's 5th–95th percentile range, "
               "so the models were trained and scored on the capped values shown in black.")

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- inside the models
section("Interpretation", "What drives the predictions")
l2, r2 = st.columns(2, gap="large")
with l2:
    st.markdown("**Stacked ensemble: Ridge meta-learner weights**")
    w = {k: v for k, v in res["meta_weights"].items() if k != "Intercept"}
    names = {"ElasticNet": "Elastic Net", "RandomForest": "Random Forest", "XGBoost": "XGBoost",
             "SVR": "SVR (RBF)"}
    wdf = pd.DataFrame({"Model": [names[k] for k in w], "Weight": list(w.values())})
    wdf = wdf.sort_values("Weight")
    fig = go.Figure(go.Bar(
        x=wdf["Weight"], y=wdf["Model"], orientation="h",
        marker=dict(color=[colors[x] for x in wdf["Model"]], cornerradius=4),
        text=[f"{v:+.3f}" for v in wdf["Weight"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme_color("ink_2")), hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    style_fig(fig, height=300, x_title="Coefficient", legend=False)
    span = wdf["Weight"].max() - min(wdf["Weight"].min(), 0)
    fig.update_xaxes(range=[min(wdf["Weight"].min(), 0) - 0.22 * span, wdf["Weight"].max() + 0.2 * span])
    fig.add_vline(x=0, line=dict(color=theme_color("axis"), width=1))
    fig.update_layout(margin=dict(l=8, r=56, t=12), bargap=0.35)
    show(fig, key="meta")
    st.caption(f"Intercept {res['meta_weights']['Intercept']:+.3f}, Ridge α = "
               f"{res['hyperparameters']['Stacked Ensemble']['alpha']:g}. Weights are fitted on "
               "out-of-fold predictions from 5-fold cross-validation.")
with r2:
    src = st.segmented_control("Importance", ["Random Forest (impurity)", "XGBoost (mean |SHAP|)"],
                               default="Random Forest (impurity)", key="imp") \
        or "Random Forest (impurity)"
    if src.startswith("Random") or not res.get("shap_top"):
        imp = pd.DataFrame(res["rf_importance_top"]).head(8)
        val = "Importance"
    else:
        imp = pd.DataFrame(res["shap_top"]).head(8)
        val = "Mean |SHAP|"
    imp = imp.sort_values(val)
    fig = go.Figure(go.Bar(
        x=imp[val], y=imp["Feature"], orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:.3f}" for v in imp[val]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme_color("ink_2")), hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    style_fig(fig, height=300, x_title=val, legend=False)
    fig.update_layout(margin=dict(l=8, r=56, t=12), bargap=0.35)
    show(fig, key="imp_fig")
    st.caption("Lag_1 = previous year's rate; Rolling_Mean / Rolling_Std = mean and standard "
               "deviation of the last three years; YoY_Change = Lag_1 − Lag_2; Country_XXX = "
               "country indicator.")

with st.expander("Tuned hyperparameters (read from the saved models)"):
    rows = [{"Model": k, "Parameter": p, "Value": str(v)}
            for k, ps in res["hyperparameters"].items() for p, v in ps.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True)

footer(res)
