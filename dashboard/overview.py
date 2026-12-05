import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import (INK_2, SEQ_LIGHT, SERIES, REPO_URL, footer, key_findings,
                              models_only, naive_row, require_data, section, show, style_fig)

res = require_data()
d, split = res["data"], res["split"]
best, nv = models_only(res).iloc[0], naive_row(res)

st.markdown(
    f"""<div class="hero">
<div class="eyebrow">Master's thesis · Strathmore University</div>
<h1>An Empirical Comparison of Machine Learning Models for Early Prediction of
Unemployment Rates Across Countries</h1>
<p class="lede">Five machine-learning models were trained on {d['year_last'] - d['year_first'] + 1}
years of World Bank / ILO unemployment data and tested on {split['test_years'][0]}–{split['test_years'][1]}.
This site presents what the thesis notebook found, including how the models compare with the
simplest forecast of all: next year's rate equals this year's.</p>
<div class="byline">Joshua Ngumi · <a href="{REPO_URL}">Code &amp; notebook on GitHub</a></div>
</div>""",
    unsafe_allow_html=True,
)
st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Series analysed", f"{d['rows_after_drop']}",
          help=f"{d['n_countries']} countries and {d['n_aggregates']} regional or income aggregates, "
               f"of {d['raw_rows']} rows in the raw file ({d['rows_all_missing']} had no data).")
c2.metric("Test forecasts", f"{split['test_n']:,}",
          help=f"Country-years from {split['test_years'][0]} to {split['test_years'][1]}; "
               f"models were trained on {split['train_years'][0]}–{split['train_years'][1]}.")
c3.metric("Best model RMSE", f"{best['RMSE']:.3f} pp", delta=best["Model"], delta_color="off",
          delta_arrow="off",
          help="Root mean squared error on the test set, in percentage points of the labour force.")
c4.metric("Naive forecast RMSE", f"{nv['RMSE']:.3f} pp",
          delta=f"{nv['RMSE'] - best['RMSE']:+.3f} pp vs best model", delta_color="inverse",
          help="Forecast = the country's rate in the previous year. Evaluated on the same test rows.")

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
left, right = st.columns([1.05, 1], gap="large")
with left:
    section("Key findings", "What the notebook shows")
    items = "".join(
        f'<div class="finding"><div class="num">{i}</div><div><div class="title">{t}</div>'
        f'<div class="body">{b}</div></div></div>'
        for i, (t, b) in enumerate(key_findings(res), 1)
    )
    st.markdown(items, unsafe_allow_html=True)

with right:
    section("Context", "Global unemployment, 1991–2024")
    g = pd.DataFrame(res["global_trend"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["Year"], y=g["Mean"] + g["Std"], line=dict(width=0),
                             hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=g["Year"], y=g["Mean"] - g["Std"], fill="tonexty",
                             fillcolor="rgba(204,227,253,0.55)", line=dict(width=0),
                             name="±1 standard deviation", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=g["Year"], y=g["Mean"], name="Mean", mode="lines",
                             line=dict(color=SERIES[0], width=2.5),
                             hovertemplate="%{x}: mean %{y:.2f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=g["Year"], y=g["Median"], name="Median", mode="lines",
                             line=dict(color=SERIES[1], width=2),
                             hovertemplate="%{x}: median %{y:.2f}%<extra></extra>"))
    for yr, label in [(2008, "Financial crisis"), (2020, "COVID-19")]:
        fig.add_vline(x=yr, line=dict(color="#c2c2c2", width=1))
        fig.add_annotation(x=yr, y=1, yref="paper", text=label, showarrow=False, xanchor="left",
                           xshift=4, yanchor="top", font=dict(size=11, color=INK_2))
    style_fig(fig, height=400, y_title="Unemployment rate (%)")
    fig.update_layout(hovermode="x unified")
    show(fig, key="global")
    st.caption(f"Mean and median across all {d['rows_after_drop']} series per year, after the "
               "notebook's cleaning (gap interpolation and 5th–95th percentile capping). "
               "Same data as the notebook's *Global Unemployment Rate Over Time* figure.")
    with st.expander("Table view"):
        st.dataframe(g.round(3), hide_index=True)

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)
section("Explore", "Where to go next")
links = [("dashboard/explore.py", "Explore the data", ":material/public:",
          "Compare countries, regions and rankings across 1991–2024."),
         ("dashboard/models.py", "Model results", ":material/leaderboard:",
          "Leaderboard, errors by year, actual vs predicted and a per-country drill-down."),
         ("dashboard/method.py", "Method", ":material/account_tree:",
          "Every step of the notebook pipeline, with its numbers and limitations.")]
for col, (page, label, icon, desc) in zip(st.columns(3, gap="medium"), links):
    with col.container(border=True):
        st.page_link(page, label=f"**{label}**", icon=icon)
        st.caption(desc)

footer(res)
