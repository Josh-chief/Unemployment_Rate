import pandas as pd
import streamlit as st

from dashboard.common import REPO_URL, footer, load_verification, require_data, section

res = require_data()
src = res["source"]

section("About", "The project, the data and how this site is checked")

left, right = st.columns([1.3, 1], gap="large")
with left:
    st.markdown(
        f"""
**Research objectives (from the notebook)**

1. Compare the predictive performance of several machine-learning models for forecasting
   unemployment across countries, using RMSE, MASE, MAPE and R².
2. Build and validate those models on historical time series with time-aware training and testing.
3. Describe unemployment patterns across countries from {res['data']['year_first']} to
   {res['data']['year_last']} with descriptive statistics, trends and visualisations.

**Data.** World Bank, World Development Indicators: *Unemployment, total (% of total labor force)
(modeled ILO estimate)*, indicator `{src['indicator']}`. Redistributed under CC BY 4.0.

**Author.** Joshua Ngumi, Strathmore University.

**Code.** Notebook, models and this dashboard: [{REPO_URL.removeprefix('https://')}]({REPO_URL})
"""
    )
    st.markdown("**Cite this work**")
    st.code(
        "@misc{ngumi2026unemployment,\n"
        "  author       = {Ngumi, Joshua},\n"
        "  title        = {An Empirical Comparison of Machine Learning Models for Early Prediction\n"
        "                  of Unemployment Rates Across Countries},\n"
        "  year         = {2026},\n"
        f"  howpublished = {{\\url{{{REPO_URL}}}}}\n"
        "}", language="bibtex")

with right:
    st.markdown("**How the numbers on this site are produced**")
    st.markdown(
        "1. `scripts/build_dashboard_data.py` repeats the notebook's preparation steps, loads the "
        "models the notebook saved and recomputes every metric.\n"
        "2. `scripts/verify_dashboard.py` compares those numbers with the notebook's printed "
        "outputs and with `model_comparison_summary.csv`. It then renders every page of this site "
        "and checks the figures that appear.\n"
        "3. The site shows only the verified data files. No result is typed in by hand.")
    ver = load_verification()
    if ver:
        ok = ver["passed"] == ver["total"]
        (st.success if ok else st.error)(
            f"{ver['passed']} of {ver['total']} consistency checks passed · {ver['run_at'][:16]} UTC")
        with st.expander("See every check"):
            st.dataframe(pd.DataFrame(ver["checks"])[["group", "check", "status", "detail"]],
                         hide_index=True)
    st.markdown("**Provenance**")
    st.dataframe(pd.DataFrame({
        "Item": ["Results generated", "Dataset", "Dataset SHA-256"]
                + [f"{k} SHA-256" for k in src["model_files_sha256"]],
        "Value": [res["generated_at"], src["dataset"], src["dataset_sha256"][:16] + "…"]
                 + [v[:16] + "…" for v in src["model_files_sha256"].values()],
    }), hide_index=True)

footer(res)
