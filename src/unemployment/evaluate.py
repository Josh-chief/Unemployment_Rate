"""Rolling-origin evaluation, metrics and significance tests.

Rolling origin (also called time-series cross-validation / backtesting):
for each test year T, every model is re-fitted using only data available at
the forecast origin T-h, then predicts year T. This gives many out-of-sample
years (calm years and crisis years) instead of one 2020-2024 window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def rolling_origin(panel, sup, models, test_years, horizon=1, verbose=True):
    """Return a long DataFrame: Code, Country, Year, Actual, Model, Pred."""
    rows = []
    for T in test_years:
        origin = T - horizon
        train = sup[sup["Year"] <= origin]
        test = sup[sup["Year"] == T]
        if test.empty or train.empty:
            continue
        panel_origin = panel[panel["Year"] <= origin]
        for m in models:
            pred = m.fit(train, panel_origin).predict(test)
            rows.append(pd.DataFrame({
                "Code": test["Code"].values, "Country": test["Country"].values,
                "Year": T, "Actual": test["Target"].values, "Model": m.name, "Pred": pred,
            }))
        if verbose:
            print(f"  test year {T}: train n={len(train):5d}, test n={len(test):3d}")
    return pd.concat(rows, ignore_index=True)


def _metrics(g, naive_mae_scale):
    e = g["Actual"] - g["Pred"]
    return pd.Series({
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "MAE": np.mean(np.abs(e)),
        "MASE": np.mean(np.abs(e)) / naive_mae_scale,
        "n": len(g),
    })


def summarise(preds, baseline="Naive (last value)", by=None):
    """Metrics per model (optionally also per `by` column), plus skill vs the baseline.

    Skill = 1 - RMSE_model / RMSE_baseline.  > 0 means the model beats the
    baseline; this is the headline number a forecasting thesis should report.
    MASE is scaled by the baseline's MAE on the same test rows (MASE < 1 = better).
    """
    keys = ["Model"] + ([by] if by else [])
    base = preds[preds["Model"] == baseline]
    if by:
        scale = base.groupby(by).apply(lambda g: np.mean(np.abs(g["Actual"] - g["Pred"])))
        out = preds.groupby(keys).apply(lambda g: _metrics(g, scale[g.name[1]])).reset_index()
    else:
        scale = np.mean(np.abs(base["Actual"] - base["Pred"]))
        out = preds.groupby(keys).apply(lambda g: _metrics(g, scale)).reset_index()

    base_rmse = out[out["Model"] == baseline].set_index(by)["RMSE"] if by else \
        out.loc[out["Model"] == baseline, "RMSE"].iloc[0]
    out["Skill_vs_Naive"] = 1 - out["RMSE"] / (out[by].map(base_rmse) if by else base_rmse)
    return out.sort_values(keys[::-1] if by else "RMSE").reset_index(drop=True)


def diebold_mariano(preds, model, baseline="Naive (last value)", horizon=1):
    """Diebold-Mariano test (Harvey-Leybourne-Newbold small-sample version).

    Countries in the same year share shocks (e.g. COVID), so individual
    country errors are NOT independent. We therefore average the squared-error
    loss differential across countries within each year and run the test on
    that yearly series. This is conservative but honest.

    Returns mean loss differential (negative = model better) and p-value.
    """
    a = preds[preds["Model"] == model].set_index(["Code", "Year"])
    b = preds[preds["Model"] == baseline].set_index(["Code", "Year"])
    j = a.merge(b, left_index=True, right_index=True, suffixes=("_m", "_b"))
    d = ((j["Actual_m"] - j["Pred_m"]) ** 2 - (j["Actual_b"] - j["Pred_b"]) ** 2)
    d = d.groupby(level="Year").mean().to_numpy()

    n = len(d)
    dbar = d.mean()
    gamma = [np.mean((d[k:] - dbar) * (d[:n - k] - dbar)) for k in range(horizon)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:
        return {"Model": model, "mean_loss_diff": dbar, "DM_stat": np.nan, "p_value": np.nan, "years": n}
    dm = dbar / np.sqrt(var)
    hln = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    stat = dm * hln
    p = 2 * stats.t.sf(abs(stat), df=n - 1)
    return {"Model": model, "mean_loss_diff": dbar, "DM_stat": stat, "p_value": p, "years": n}


def bootstrap_skill_ci(preds, model, baseline="Naive (last value)", n_boot=2000, seed=0):
    """95% CI for RMSE skill vs baseline, resampling whole countries (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    a = preds[preds["Model"] == model].set_index(["Code", "Year"])
    b = preds[preds["Model"] == baseline].set_index(["Code", "Year"])
    j = a.merge(b, left_index=True, right_index=True, suffixes=("_m", "_b")).reset_index()
    j["se_m"] = (j["Actual_m"] - j["Pred_m"]) ** 2
    j["se_b"] = (j["Actual_b"] - j["Pred_b"]) ** 2
    per_c = j.groupby("Code")[["se_m", "se_b"]].agg(["sum", "count"])
    sm, sb = per_c[("se_m", "sum")].to_numpy(), per_c[("se_b", "sum")].to_numpy()
    cnt = per_c[("se_m", "count")].to_numpy()
    idx = rng.integers(0, len(sm), size=(n_boot, len(sm)))
    skill = 1 - np.sqrt(sm[idx].sum(1) / cnt[idx].sum(1)) / np.sqrt(sb[idx].sum(1) / cnt[idx].sum(1))
    return np.percentile(skill, [2.5, 97.5])
