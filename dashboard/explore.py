import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common import (SERIES, footer, load_panel, require_data, section, show,
                              style_fig, theme_color)

res = require_data()
panel = load_panel()
d = res["data"]

section("Explore", "Unemployment by country and region",
        f"{d['n_countries']} countries and {d['n_aggregates']} World Bank aggregates, "
        f"{d['year_first']}–{d['year_last']}. Interior gaps are interpolated, as in the notebook.")

MAX_SERIES = len(SERIES)
DEFAULT = ["Kenya", "Nigeria", "South Africa", "Egypt, Arab Rep."]
regions = ["All regions"] + sorted(r for r in panel["Region"].unique() if r != "Other")

# ---------------------------------------------------------------- filter row
f1, f2, f3, f4 = st.columns([1.1, 2.3, 1.5, 1.6], gap="medium")
region = f1.selectbox("Region", regions)
pool = panel if region == "All regions" else panel[panel["Region"] == region]
options = sorted(pool["Country"].unique())
if "countries" not in st.session_state:
    st.session_state["countries"] = [c for c in DEFAULT if c in options]
st.session_state["countries"] = [c for c in st.session_state["countries"]
                                 if c in set(panel["Country"])]
options = sorted(set(options) | set(st.session_state["countries"]))
countries = f2.multiselect("Countries or aggregates", options, key="countries",
                           max_selections=MAX_SERIES,
                           help=f"Up to {MAX_SERIES} at a time so every line keeps a distinct colour.")
yr = f3.slider("Years", d["year_first"], d["year_last"], (d["year_first"], d["year_last"]))
mode = f4.segmented_control("Values", ["Reported", "Capped"], default="Reported",
                            help="Capped = the notebook's model input, with every year limited to "
                                 "its 5th–95th percentile. The models were trained and scored on "
                                 "these values.") or "Reported"
col = "Rate" if mode == "Reported" else "Rate (capped)"

# Stable colours: a country keeps its colour while it stays selected.
cmap = st.session_state.setdefault("color_map", {})
for c in list(cmap):
    if c not in countries:
        del cmap[c]
for c in countries:
    if c not in cmap:
        cmap[c] = next(s for s in SERIES if s not in cmap.values())

sel = panel[panel["Country"].isin(countries) & panel["Year"].between(*yr)]

# ---------------------------------------------------------------- trend chart
if not countries:
    st.info("Pick at least one country or aggregate above.")
else:
    fig = go.Figure()
    for c in countries:
        s = sel[sel["Country"] == c].sort_values("Year")
        fig.add_trace(go.Scatter(
            x=s["Year"], y=s[col], name=c, mode="lines",
            line=dict(color=cmap[c], width=2.25),
            hovertemplate=f"<b>{c}</b> %{{x}}: %{{y:.2f}}%<extra></extra>"))
        if len(countries) <= 4 and len(s):
            last = s.iloc[-1]
            fig.add_annotation(x=last["Year"], y=last[col], text=f"{last[col]:.1f}%",
                               showarrow=False, xanchor="left", xshift=6,
                               font=dict(size=11, color=theme_color("ink")))
    style_fig(fig, height=440, y_title="Unemployment rate (% of labour force)")
    fig.update_layout(hovermode="x unified", margin=dict(r=48))
    show(fig, key="trend")

    interp = sel[sel["Interpolated"]]
    notes = []
    if len(interp):
        notes.append(f"{len(interp)} value(s) in this view were interpolated by the notebook "
                     f"({', '.join(sorted(interp['Country'].unique()))}).")
    if mode != "Reported":
        diff = sel[(sel["Rate"] - sel["Rate (capped)"]).abs() > 1e-6]
        notes.append(f"Capping changed {len(diff)} of {len(sel)} values in this view.")
    if notes:
        st.caption(" ".join(notes))

    with st.expander("Table view and download"):
        wide = sel.pivot(index="Year", columns="Country", values=col)[countries].round(2)
        st.dataframe(wide)
        st.download_button("Download CSV", sel.to_csv(index=False).encode(),
                           "unemployment_selection.csv", "text/csv")

st.markdown('<div class="spacer"></div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- ranking
countries_only = panel[panel["Type"] == "Country"]
left, right = st.columns(2, gap="large")
with left:
    section("Ranking", "Highest and lowest rates")
    rc1, rc2 = st.columns([1, 1])
    year = rc1.selectbox("Year", list(range(d["year_last"], d["year_first"] - 1, -1)))
    side = rc2.segmented_control("Show", ["Highest", "Lowest"], default="Highest") or "Highest"
    snap = countries_only[countries_only["Year"] == year]
    top = (snap.nlargest(15, col) if side == "Highest" else snap.nsmallest(15, col))
    top = top.sort_values(col, ascending=side != "Highest")
    fig = go.Figure(go.Bar(
        x=top[col], y=top["Country"], orientation="h",
        marker=dict(color=SERIES[0], cornerradius=4),
        text=[f"{v:.1f}%" for v in top[col]], textposition="outside", cliponaxis=False,
        textfont=dict(color=theme_color("ink_2"), size=11),
        hovertemplate="<b>%{y}</b>: %{x:.2f}%<extra></extra>"))
    style_fig(fig, height=500, x_title="Unemployment rate (%)", legend=False)
    fig.update_layout(bargap=0.28, margin=dict(r=48))
    fig.update_yaxes(showgrid=False, categoryorder="array", categoryarray=list(top["Country"])[::-1])
    fig.update_xaxes(showgrid=True, gridcolor=theme_color("grid"))
    show(fig, key="rank")
    st.caption(f"{side} 15 of {snap['Country'].nunique()} countries in {year} "
               f"({mode.lower()} values; aggregates excluded).")

with right:
    section("Spread", "How far apart countries are")
    q = (countries_only[countries_only["Year"].between(*yr)].groupby("Year")[col]
         .quantile([.1, .25, .5, .75, .9]).unstack())
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=q.index, y=q[0.9], line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=q.index, y=q[0.1], fill="tonexty",
                             fillcolor=theme_color("seq_light"),
                             line=dict(width=0), name="10th–90th percentile",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=q.index, y=q[0.75], line=dict(width=0), hoverinfo="skip",
                             showlegend=False))
    fig.add_trace(go.Scatter(x=q.index, y=q[0.25], fill="tonexty",
                             fillcolor=theme_color("seq_mid"),
                             line=dict(width=0), name="25th–75th percentile",
                             hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=q.index, y=q[0.5], name="Median country", mode="lines",
                             line=dict(color=SERIES[0], width=2.5),
                             customdata=q[[0.1, 0.25, 0.75, 0.9]].to_numpy(),
                             hovertemplate=("%{x}: median %{y:.2f}%<br>IQR %{customdata[1]:.1f}–"
                                            "%{customdata[2]:.1f}% · P10–P90 %{customdata[0]:.1f}–"
                                            "%{customdata[3]:.1f}%<extra></extra>")))
    style_fig(fig, height=500, y_title="Unemployment rate (%)")
    fig.update_layout(hovermode="x")
    show(fig, key="spread")
    st.caption(f"Distribution across the {countries_only['Country'].nunique()} countries each year.")
    with st.expander("Table view"):
        st.dataframe(q.round(2).rename(columns=lambda c: f"P{int(c * 100)}"))

footer(res)
