"""Shared loaders, styling and text helpers for the dashboard pages.

Every number shown on the site comes from ``dashboard_data/``, which
``scripts/build_dashboard_data.py`` rebuilds from the notebook's pipeline and
saved models. Nothing here hard-codes a result.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dashboard_data"
REPO_URL = "https://github.com/Josh-chief/Unemployment_Rate"

# ---------------------------------------------------------------- palette
# Validated categorical order (adjacent CVD ΔE ≥ 11.8, light surface).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BASELINE = "#3d3d3d"  # the naive forecast: neutral ink, not a categorical hue
MODEL_ORDER = ["Stacked Ensemble", "Elastic Net", "XGBoost", "Random Forest", "SVR (RBF)"]
NAIVE = "Naive (last value)"
SEQ_LIGHT, SEQ_MID = "#cce3fd", "#84b9f3"
FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif'


# ---------------------------------------------------------------- data
@st.cache_data(show_spinner=False)
def load_results() -> dict:
    return json.loads((DATA_DIR / "notebook_results.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_panel() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "panel.csv")


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "test_predictions.csv")


def load_verification() -> dict | None:
    path = DATA_DIR / "verification.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def require_data() -> dict:
    if not (DATA_DIR / "notebook_results.json").exists():
        st.error("Dashboard data is missing. Run `python scripts/build_dashboard_data.py`.")
        st.stop()
    return load_results()


def leaderboard(res: dict) -> pd.DataFrame:
    return pd.DataFrame(res["leaderboard"])


def models_only(res: dict) -> pd.DataFrame:
    lb = leaderboard(res)
    return lb[~lb["Is baseline"]].sort_values("RMSE").reset_index(drop=True)


def naive_row(res: dict) -> pd.Series:
    lb = leaderboard(res)
    return lb[lb["Is baseline"]].iloc[0]


def theme_color(name: str) -> str:
    dark = st.session_state.get("dark_mode", False)
    colors = {
        "ink": "#e6edf3" if dark else INK,
        "ink_2": "#a8b3c2" if dark else INK_2,
        "grid": "#303945" if dark else GRID,
        "axis": "#637080" if dark else AXIS,
        "baseline": "#a6afbb" if dark else BASELINE,
        "surface": "#161b22" if dark else "#ffffff",
        "wash": "#1f2937" if dark else "#f6f8fb",
        "seq_light": "rgba(37,125,224,0.18)" if dark else SEQ_LIGHT,
        "seq_mid": "rgba(37,125,224,0.32)" if dark else SEQ_MID,
    }
    return colors[name]


def model_colors() -> dict[str, str]:
    return {**{m: SERIES[i] for i, m in enumerate(MODEL_ORDER)},
            NAIVE: theme_color("baseline")}


# ---------------------------------------------------------------- findings
def key_findings(res: dict) -> list[tuple[str, str]]:
    """Headline findings, each derived from the rebuilt results (never typed in)."""
    m = models_only(res)
    nv = naive_row(res)
    best, second = m.iloc[0], m.iloc[1]
    main4 = m[m["Model"] != "SVR (RBF)"]
    split = res["split"]
    out = []

    out.append((
        f"{best['Model']} has the lowest error of the five models",
        f"Test RMSE {best['RMSE']:.3f} percentage points, just ahead of {second['Model']} "
        f"({second['RMSE']:.3f}). Elastic Net, XGBoost, Random Forest and the ensemble all reach "
        f"R² between {main4['R2'].min():.3f} and {main4['R2'].max():.3f}.",
    ))

    beaten_by_naive = m[m["RMSE"] > nv["RMSE"]]
    if len(beaten_by_naive) == len(m):
        gap = 100 * (best["RMSE"] / nv["RMSE"] - 1)
        out.append((
            "Simply repeating last year's rate does better than every model",
            f"On the same {split['test_n']:,} test country-years, the naive forecast scores RMSE "
            f"{nv['RMSE']:.3f} and R² {nv['R2']:.3f}. The best model's RMSE is {gap:.1f}% higher. "
            "A high R² here mostly reflects how persistent unemployment is.",
        ))
    else:
        winners = ", ".join(m[m["RMSE"] < nv["RMSE"]]["Model"])
        out.append((
            "Some models beat the naive forecast",
            f"{winners} score below the naive RMSE of {nv['RMSE']:.3f} on the same test rows.",
        ))

    if (m["MASE"] > 1).all():
        out.append((
            "MASE is above 1 for every model",
            f"MASE ranges from {m['MASE'].min():.2f} to {m['MASE'].max():.2f}. In the notebook's "
            f"definition this means each model's test error is larger than the naive error seen in "
            f"training (Q = {split['Q']:.3f} pp).",
        ))

    imp = res["rf_importance_top"][0]
    shap_top = res["shap_top"][0]["Feature"] if res.get("shap_top") else None
    dummies = 1 - res["rf_importance_non_country_share"]
    shap_txt = f" and is also the top SHAP feature for XGBoost" if shap_top == imp["Feature"] else ""
    out.append((
        f"Last year's rate ({imp['Feature']}) does most of the work",
        f"It carries {imp['Importance']:.0%} of Random Forest importance{shap_txt}. The "
        f"{res['features']['n_country_dummies']} country indicators together carry {dummies:.1%}.",
    ))

    by = pd.DataFrame(res["by_year"])
    piv = by.pivot(index="Year", columns="Model", values="RMSE")
    diff = piv[best["Model"]] - piv[NAIVE]
    worst_year = int(diff.idxmax())
    won = [int(y) for y in diff.index if diff[y] < 0]
    tail = (f" It beats the naive forecast only in {', '.join(map(str, won))}."
            if won else " It does not beat the naive forecast in any test year.")
    out.append((
        f"The gap is widest in {worst_year}",
        f"{best['Model']} RMSE {piv.loc[worst_year, best['Model']]:.2f} against "
        f"{piv.loc[worst_year, NAIVE]:.2f} for the naive forecast.{tail}",
    ))
    return out


# ---------------------------------------------------------------- styling
def style_fig(fig: go.Figure, height: int = 420, x_title: str | None = None,
              y_title: str | None = None, legend: bool = True) -> go.Figure:
    surface = theme_color("surface")
    fig.update_layout(
        template="none", height=height, paper_bgcolor=surface, plot_bgcolor=surface,
        font=dict(family=FONT, size=13, color=theme_color("ink")),
        margin=dict(l=8, r=16, t=36 if legend else 12, b=8),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, xanchor="left",
                    font=dict(color=theme_color("ink_2"), size=12),
                    bgcolor="rgba(0,0,0,0)", title=None),
        hoverlabel=dict(bgcolor=surface, bordercolor=theme_color("grid"),
                        font=dict(family=FONT, color=theme_color("ink"))),
    )
    fig.update_xaxes(title=x_title, automargin=True, title_standoff=10, showgrid=False,
                     showline=True, linecolor=theme_color("axis"),
                     ticks="outside", tickcolor=theme_color("axis"),
                     tickfont=dict(color=theme_color("ink_2")),
                     title_font=dict(color=theme_color("ink_2"), size=12), zeroline=False)
    fig.update_yaxes(title=y_title, automargin=True, title_standoff=10, showgrid=True,
                     gridcolor=theme_color("grid"), gridwidth=1, showline=False,
                     tickfont=dict(color=theme_color("ink_2")),
                     title_font=dict(color=theme_color("ink_2"), size=12),
                     zeroline=False)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, theme=None, key=key,
                    config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]})


def section(eyebrow: str, title: str, lede: str | None = None) -> None:
    html = f'<div class="eyebrow">{eyebrow}</div><h2 class="section-title">{title}</h2>'
    if lede:
        html += f'<p class="lede">{lede}</p>'
    st.markdown(html, unsafe_allow_html=True)


def callout(text: str, tone: str = "info") -> None:
    st.markdown(f'<div class="callout callout-{tone}">{text}</div>', unsafe_allow_html=True)


CSS = """
<style>
:root { --ink:#191919; --ink-2:#5f6368; --line:#e6e8eb; --accent:#257de0;
        --wash:#f6f8fb; --surface:#fff; }
html, body, [class*="css"] { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
.block-container { max-width: 1180px; padding-top: 4.2rem; padding-bottom: 4rem; }
h1, h2, h3 { letter-spacing: -0.015em; color: var(--ink); }
.eyebrow { font-size: .78rem; font-weight: 600; letter-spacing: .08em; text-transform: uppercase;
           color: var(--accent); margin-bottom: .35rem; }
.hero h1 { font-size: clamp(1.9rem, 3.4vw, 2.7rem); line-height: 1.15; font-weight: 750;
           margin: 0 0 .9rem 0; padding: 0; }
.hero .lede { font-size: 1.12rem; max-width: 780px; }
.lede { color: var(--ink-2); font-size: 1.02rem; line-height: 1.6; max-width: 820px; margin-top: .2rem; }
.byline { color: var(--ink-2); font-size: .92rem; margin-top: .6rem; }
.byline a { color: var(--ink-2); }
h2.section-title, [data-testid="stMarkdownContainer"] h2.section-title { font-size: 1.45rem !important;
  font-weight: 700; margin: 0 0 .2rem 0; padding: 0 !important; line-height: 1.3; }
.spacer { height: 1.6rem; }
[data-testid="stMetric"] { background: var(--surface); border: 1px solid var(--line) !important;
                           border-radius: 14px; padding: 1rem 1.1rem; }
[data-testid="stMetricLabel"] p { color: var(--ink-2); font-size: .86rem; font-weight: 500; }
[data-testid="stMetricValue"] { font-size: 1.85rem; font-weight: 700; color: var(--ink); }
.finding { display: flex; gap: .9rem; padding: 1rem 0; border-top: 1px solid var(--line); }
.finding:first-child { border-top: none; }
.finding .num { flex: 0 0 2rem; height: 2rem; border-radius: 999px; background: var(--wash);
                color: var(--accent); font-weight: 700; display: flex; align-items: center;
                justify-content: center; font-size: .95rem; }
.finding .title { font-weight: 650; color: var(--ink); margin-bottom: .2rem; }
.finding .body { color: var(--ink-2); line-height: 1.55; }
.callout { border-radius: 12px; padding: .95rem 1.1rem; line-height: 1.55; margin: .4rem 0 1rem 0;
           border: 1px solid var(--line); background: var(--wash); color: var(--ink); }
.callout-warn { background: #fff8eb; border-color: #f6dfb0; }
.callout-good { background: #eefaf1; border-color: #c4e8cd; }
.step { border: 1px solid var(--line); border-radius: 14px; padding: 1.05rem 1.15rem; height: 100%;
        background: var(--surface); }
.step .k { font-size: .75rem; font-weight: 650; color: var(--accent); text-transform: uppercase;
           letter-spacing: .07em; }
.step .t { font-weight: 650; margin: .25rem 0 .35rem 0; }
.step .d { color: var(--ink-2); font-size: .93rem; line-height: 1.55; }
.step .big { font-size: 1.5rem; font-weight: 700; color: var(--ink); }
.foot { color: var(--ink-2); font-size: .85rem; border-top: 1px solid var(--line);
        margin-top: 3rem; padding-top: 1rem; }
.foot a { color: var(--ink-2); }
.chip { display:inline-block; padding:.12rem .55rem; border-radius:999px; font-size:.8rem;
        border:1px solid var(--line); color: var(--ink-2); margin-right:.3rem; }
.st-key-theme_toggle { position:fixed; top:.35rem; left:435px; right:auto; width:auto; z-index:1001; }
.st-key-theme_toggle button { min-height:2rem; width:2rem; padding:0; border:0;
  color:#e5806c; background:transparent; }
.st-key-theme_toggle button [data-testid="stIconMaterial"] { font-size:13px; }
.st-key-theme_toggle button:hover { color:#f3a18d; background:rgba(255,255,255,.08); }
.st-key-theme_toggle button p {
  position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden;
  clip:rect(0,0,0,0); white-space:nowrap; border:0;
}
[data-testid="stHeader"] { z-index:1000 !important; }
@media (max-width:480px) {
  .st-key-theme_toggle { left:auto; right:1.75rem; }
}
</style>
"""

DARK_CSS = """
<style>
:root {
  color-scheme: dark;
  --ink:#e6edf3; --ink-2:#a8b3c2; --line:#303945; --accent:#70b7ff;
  --wash:#1f2937; --surface:#161b22;
}
.stApp {
  --primary-color:#70b7ff;
  --background-color:#0e1117;
  --secondary-background-color:#161b22;
  --text-color:#e6edf3;
  --border-color:#303945;
  background-color:#0e1117;
  color:#e6edf3;
}
[data-testid="stAppViewContainer"] { background-color:#0e1117; }
[data-testid="stHeader"] {
  height:46px; min-height:46px; background:#0b0b0b;
  border-bottom:1px solid #252525;
}
[data-testid="stToolbar"] { height:45px; min-height:45px; padding-left:8px; }
[data-testid="stTopNavLinkContainer"] { height:45px; }
.st-key-theme_toggle { left:475px; }
[data-testid="stTopNavLink"] {
  position:relative; height:45px; padding:0 .7rem; border-radius:0 !important;
  background:transparent !important; color:#bdbdbd !important; font-size:.72rem;
}
[data-testid="stTopNavLink"] span { color:inherit !important; }
[data-testid="stTopNavLink"][aria-current="page"] {
  color:#f2f2f2 !important; border-bottom:0;
}
[data-testid="stTopNavLink"][aria-current="page"]::after {
  content:""; position:absolute; left:.7rem; right:.7rem; bottom:2px;
  height:2px; background:#00d7a4;
}
[data-testid="stTopNavLink"]:hover { color:#fff !important; }
[data-testid="stPageLink-NavLink"] {
  color:#e6edf3 !important; text-decoration:none !important;
}
[data-testid="stPageLink-NavLink"] [data-testid="stMarkdownContainer"],
[data-testid="stPageLink-NavLink"] strong {
  color:#e6edf3 !important;
}
[data-testid="stPageLink-NavLink"] [data-testid="stIconMaterial"] {
  color:#70b7ff !important;
}
[data-testid="stPageLink-NavLink"]:hover,
[data-testid="stPageLink-NavLink"]:hover [data-testid="stIconMaterial"] {
  color:#9bd1ff !important;
}
[data-testid="stPageLink-NavLink"]:focus-visible {
  outline:2px solid #70b7ff; outline-offset:3px; border-radius:4px;
}
[data-testid="stSidebar"] { background-color:#111720; }
[data-testid="stMetric"], .step { background:var(--surface); }
[data-testid="stMetricDelta"]:not(:has(svg)) {
  color:#d5dde7 !important; background:rgba(148,163,184,.16) !important;
}
[data-testid="stMetricDelta"]:not(:has(svg)) > div {
  color:#d5dde7 !important; font-weight:600;
}
.callout-warn { background:#332713; border-color:#66502b; }
.callout-good { background:#183122; border-color:#315a40; }
</style>
"""


def footer(res: dict) -> None:
    ver = load_verification()
    ver_txt = ""
    if ver:
        ver_txt = (f" · {ver['passed']}/{ver['total']} consistency checks passed on "
                   f"{ver['run_at'][:10]}")
    st.markdown(
        f'<div class="foot">Data: World Bank WDI, {res["source"]["indicator"]} (ILO modelled '
        f'estimate), CC BY 4.0 · Results rebuilt from <code>Unemployment_Rates.ipynb</code> on '
        f'{res["generated_at"][:10]}{ver_txt} · <a href="{REPO_URL}">Source code</a></div>',
        unsafe_allow_html=True,
    )
