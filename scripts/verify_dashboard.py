"""Verify that the dashboard tells the same story as the notebook.

Checks, in four groups:

A. Notebook outputs  - every number the notebook printed (shapes, counts, Q,
                       metrics, tuned parameters) equals the rebuilt value.
                       Cells without saved output are reported as SKIP.
B. Saved artefacts   - model_comparison_summary.csv, feature_columns.json and
                       the model files match what the dashboard data was built from.
C. Recomputation     - metrics recomputed from the exported predictions and the
                       panel with plain numpy (no sklearn, no build code) agree.
D. Rendered site     - every page renders without errors, shows the right
                       numbers, and contains no claim the results contradict.

Writes dashboard_data/verification.json and exits non-zero on any FAIL.

    python scripts/verify_dashboard.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # `streamlit run` does this for app.py; AppTest does not
DATA = ROOT / "dashboard_data"
NB = ROOT / "Unemployment_Rates.ipynb"
PAGES = ["dashboard/overview.py", "dashboard/explore.py", "dashboard/models.py",
         "dashboard/method.py", "dashboard/about.py"]

checks: list[dict] = []


def check(group: str, name: str, ok: bool | None, detail: str = "") -> None:
    status = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    checks.append({"group": group, "check": name, "status": status, "detail": detail})


def close(a, b, tol):
    return a is not None and b is not None and abs(float(a) - float(b)) <= tol


def num(s: str) -> float:
    return float(s.replace(",", ""))


# ======================================================================= load
res = json.loads((DATA / "notebook_results.json").read_text(encoding="utf-8"))
lb = pd.DataFrame(res["leaderboard"]).set_index("Model")
d, f, sp = res["data"], res["features"], res["split"]

nb = json.loads(NB.read_text(encoding="utf-8"))
nb_text = ""
for cell in nb["cells"]:
    for o in cell.get("outputs", []):
        t = o.get("text") or o.get("data", {}).get("text/plain", "")
        nb_text += ("".join(t) if isinstance(t, list) else t) + "\n"


def nb_find(pattern: str):
    m = re.search(pattern, nb_text)
    return m.groups() if m else None


# ======================================================================= A
G = "A. Notebook outputs"
expect = [
    (r"Raw dataset shape: \((\d+), (\d+)\)", lambda g: (int(g[0]), int(g[1])),
     (d["raw_rows"], d["raw_cols"]), "raw dataset shape"),
    (r"Year columns detected: (\d+) \((\d+)\D(\d+)\)", lambda g: tuple(map(int, g)),
     (d["n_years"], d["year_first"], d["year_last"]), "year columns"),
    (r"Missing values in year columns: (\d+) \(([\d.]+)%\)", lambda g: (int(g[0]), float(g[1])),
     (d["missing_cells"], round(d["missing_pct"], 1)), "missing cells and share"),
    (r"ALL data missing:\s+(\d+)", lambda g: int(g[0]), d["rows_all_missing"], "rows all missing"),
    (r"PARTIAL data missing:\s+(\d+)", lambda g: int(g[0]), d["rows_partial_missing"],
     "rows partially missing"),
    (r"COMPLETE data:\s+(\d+)", lambda g: int(g[0]), d["rows_complete"], "rows complete"),
    (r"After dropping all-missing countries: (\d+) rows", lambda g: int(g[0]),
     d["rows_after_drop"], "rows after dropping empty series"),
    (r"Remaining missing values after interpolation: (\d+)", lambda g: int(g[0]),
     d["remaining_missing_after_interp"], "missing after interpolation"),
    (r"Outlier countries detected: (\d+)", lambda g: int(g[0]), d["outliers_detected"],
     "Isolation Forest outlier count"),
    (r"Feature-engineered dataset shape: \((\d+), (\d+)\)", lambda g: [int(g[0]), int(g[1])],
     f["engineered_shape"], "engineered dataset shape"),
    (r"Year range: (\d+) \S (\d+)", lambda g: [int(g[0]), int(g[1])], f["engineered_years"],
     "engineered year range"),
    (r"Total features: (\d+)", lambda g: int(g[0]), f["n_features"], "total features"),
    (r"Lag features:\s+(\d+)", lambda g: int(g[0]), f["n_lag"], "lag features"),
    (r"Rolling stats:\s+(\d+)", lambda g: int(g[0]), f["n_rolling"], "rolling features"),
    (r"YoY change:\s+(\d+)", lambda g: int(g[0]), f["n_yoy"], "YoY features"),
    (r"Country dummies:\s+(\d+)", lambda g: int(g[0]), f["n_country_dummies"], "country dummies"),
    (r"Train set: ([\d,]+) samples \((\d+)\D(\d+)\)", lambda g: (int(num(g[0])), int(g[1]), int(g[2])),
     (sp["train_n"], *sp["train_years"]), "train size and years"),
    (r"Test set:\s+([\d,]+) samples \((\d+)\D(\d+)\)", lambda g: (int(num(g[0])), int(g[1]), int(g[2])),
     (sp["test_n"], *sp["test_years"]), "test size and years"),
    (r"MASE scaling factor Q .*?: ([\d.]+)", lambda g: float(g[0]), round(sp["Q"], 4),
     "MASE scale Q"),
]
for pat, conv, want, name in expect:
    g = nb_find(pat)
    if g is None:
        check(G, name, None, "no saved output in the notebook")
        continue
    got = conv(g)
    check(G, name, got == want, f"notebook {got} · site {want}")

g = nb_find(r"Outlier country names:\s*\[([^\]]+)\]")
if g:
    names = re.findall(r"'([^']+)'", g[0])
    check(G, "outlier country names", names == d["outlier_names"],
          f"{len(names)} names in notebook")
else:
    check(G, "outlier country names", None, "no saved output")

# Post-capping describe() table (cell 23)
desc_block = re.search(r"\s+1991\s+2000\s+2010\s+2020\s+2024\n((?:\w+%?\s+[\d.\s]+\n?)+)", nb_text)
if desc_block:
    bad = []
    for line in desc_block.group(1).strip().splitlines():
        parts = line.split()
        stat, vals = parts[0], [float(v) for v in parts[1:]]
        for yr, v in zip(["1991", "2000", "2010", "2020", "2024"], vals):
            site = d["post_cap_describe"][yr][stat]
            if not close(v, site, 0.006):
                bad.append(f"{stat} {yr}: {v} vs {site}")
    check(G, "post-capping summary statistics", not bad, "; ".join(bad) or "8 stats × 5 years")
else:
    check(G, "post-capping summary statistics", None, "no saved output")

# Every "<Model>:\n RMSE ... MASE" block the notebook printed
blocks = re.findall(r"  ([^\n:]+):\n\s+RMSE:\s+([\d.]+)\n\s+MAE:\s+([\d.]+)\n\s+R²:\s+([\d.]+)\n"
                    r"\s+MAPE:\s+([\d.]+)%\n\s+MASE:\s+([\d.]+)", nb_text)
seen = set()
for name, rmse, mae, r2, mape, mase in blocks:
    name = name.strip()
    seen.add(name)
    if name not in lb.index:
        check(G, f"{name} metrics", False, "model printed by notebook is missing on the site")
        continue
    row = lb.loc[name]
    ok = (close(rmse, row["RMSE"], 5e-5) and close(mae, row["MAE"], 5e-5)
          and close(r2, row["R2"], 5e-5) and close(mape, row["MAPE (%)"], 5e-3)
          and close(mase, row["MASE"], 5e-5))
    check(G, f"{name} test metrics", ok,
          f"notebook RMSE {rmse} · site {row['RMSE']:.4f}; MASE {mase} · {row['MASE']:.4f}")
# The notebook's own final comparison table (cell 51, "MODEL COMPARISON SUMMARY")
tbl = re.search(r"MODEL COMPARISON SUMMARY[\s\S]*?\n\s+Model\s+RMSE\s+MAE\s+R2\s+MAPE \(%\)\s+MASE\n"
                r"((?:.+\n)+?)(?:\S*\s*Best model|\Z)", nb_text)
if tbl:
    rows = re.findall(r"^\s*(.+?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$",
                      tbl.group(1), re.M)
    for name, rmse, mae, r2, mape, mase in rows:
        seen.add(name)
        ok = name in lb.index and all(close(a, lb.loc[name, c], 5e-5 if c != "MAPE (%)" else 5e-4)
                                      for a, c in zip([rmse, mae, r2, mape, mase],
                                                      ["RMSE", "MAE", "R2", "MAPE (%)", "MASE"]))
        check(G, f"{name}: row of the notebook's comparison table", ok,
              f"notebook RMSE {rmse} · site {lb.loc[name, 'RMSE']:.4f}" if name in lb.index
              else "missing on the site")
    best_nb = nb_find(r"Best model: (.+?) \(RMSE")
    if best_nb:
        site_best = lb[~lb["Is baseline"].astype(bool)]["RMSE"].idxmin()
        check(G, "best model named by the notebook", best_nb[0] == site_best,
              f"notebook {best_nb[0]} · site {site_best}")
else:
    check(G, "notebook comparison table", None, "no saved output")

for name in ["Stacked Ensemble", "Elastic Net", "XGBoost", "Random Forest", "SVR (RBF)"]:
    if name not in seen:
        check(G, f"{name} test metrics", None,
              "cell has no saved output (checked against model_comparison_summary.csv in B)")

g = nb_find(r"Best parameters: (\{'elasticnet__[^}]+\})")
if g:
    p = eval(g[0], {})  # literal dict printed by the notebook
    hp = res["hyperparameters"]["Elastic Net"]
    check(G, "Elastic Net tuned parameters",
          close(p["elasticnet__alpha"], hp["alpha"], 1e-12)
          and close(p["elasticnet__l1_ratio"], hp["l1_ratio"], 1e-12), str(p))
for key, model in [("rf__", "Random Forest"), ("xgb__", "XGBoost"), ("svr__", "SVR (RBF)")]:
    g = nb_find(r"Best parameters: (\{'" + key + r"[^}]+\})")
    if g:
        p = {k.split("__")[1]: v for k, v in eval(g[0], {}).items()}
        hp = res["hyperparameters"][model]
        check(G, f"{model} tuned parameters", all(str(hp[k]) == str(v) for k, v in p.items()),
              str(p))
    else:
        check(G, f"{model} tuned parameters", None, "no saved output (read from saved model)")

g = nb_find(r"Meta-learner coefficients.*?:\n((?:\s+\w+: -?[\d.]+\n)+)")
if g:
    coefs = dict(re.findall(r"(\w+): (-?[\d.]+)", g[0]))
    ok = all(close(v, res["meta_weights"][k], 5e-5) for k, v in coefs.items())
    check(G, "meta-learner coefficients", ok, str(coefs))
else:
    check(G, "meta-learner coefficients", None, "no saved output (read from saved model)")

# ======================================================================= B
G = "B. Saved artefacts"
summary = pd.read_csv(ROOT / "model_comparison_summary.csv").set_index("Model")
for name, row in summary.iterrows():
    if name not in lb.index:
        check(G, f"{name} in model_comparison_summary.csv", False, "missing on the site")
        continue
    diffs = {c: abs(row[c] - lb.loc[name, c]) for c in ["RMSE", "MAE", "R2", "MAPE (%)", "MASE"]}
    check(G, f"{name} matches model_comparison_summary.csv", max(diffs.values()) < 1e-6,
          f"max abs diff {max(diffs.values()):.2e}")
check(G, "same model set as the notebook summary",
      set(summary.index) == set(lb.index[~lb["Is baseline"].astype(bool)]),
      f"{sorted(summary.index)}")
check(G, "best model by RMSE agrees", summary["RMSE"].idxmin() ==
      lb[~lb["Is baseline"].astype(bool)]["RMSE"].idxmin(), summary["RMSE"].idxmin())

cols = json.loads((ROOT / "feature_columns.json").read_text())
check(G, "feature_columns.json size", len(cols) == f["n_features"], f"{len(cols)} columns")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


stale = [k for k, v in res["source"]["model_files_sha256"].items() if sha(ROOT / k) != v]
check(G, "dashboard data built from the current saved models", not stale,
      "stale: " + ", ".join(stale) if stale else "all model hashes match")
check(G, "dashboard data built from the current dataset",
      sha(ROOT / res["source"]["dataset"]) == res["source"]["dataset_sha256"], "SHA-256")
copy = ROOT / "data" / "Unemployment_Rate_Dataset.csv"
if copy.exists():
    check(G, "data/ copy of the dataset is identical", sha(copy) == res["source"]["dataset_sha256"])

# ======================================================================= C
G = "C. Independent recomputation"
preds = pd.read_csv(DATA / "test_predictions.csv")
panel = pd.read_csv(DATA / "panel.csv")
check(G, "prediction rows = test size", len(preds) == sp["test_n"], f"{len(preds)} rows")
y = preds["Actual (capped)"].to_numpy()
for name in lb.index:
    p = preds[name].to_numpy()
    e = y - p
    rmse = np.sqrt(np.mean(e ** 2))
    mae = np.mean(np.abs(e))
    r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
    ok = close(rmse, lb.loc[name, "RMSE"], 1e-5) and close(mae, lb.loc[name, "MAE"], 1e-5) \
        and close(r2, lb.loc[name, "R2"], 1e-5) and close(mae / sp["Q"], lb.loc[name, "MASE"], 1e-4)
    check(G, f"{name}: RMSE/MAE/R²/MASE from exported predictions", ok, f"RMSE {rmse:.6f}")

# Naive forecast straight from the panel: previous year's capped value.
pc = panel.sort_values(["Code", "Year"]).copy()
pc["prev"] = pc.groupby("Code")["Rate (capped)"].shift(1)
t = pc[pc["Year"].between(*sp["test_years"])].dropna(subset=["prev"])
naive_rmse = np.sqrt(np.mean((t["Rate (capped)"] - t["prev"]) ** 2))
check(G, "naive RMSE recomputed from the panel", close(naive_rmse, sp["naive_rmse_test"], 1e-3),
      f"{naive_rmse:.4f} vs {sp['naive_rmse_test']:.4f}")
by = pd.DataFrame(res["by_year"])
bad = []
for (yr, name), row in by.set_index(["Year", "Model"]).iterrows():
    s = preds[preds["Year"] == yr]
    r = np.sqrt(np.mean((s["Actual (capped)"] - s[name]) ** 2))
    if not close(r, row["RMSE"], 1e-5):
        bad.append(f"{name} {yr}")
check(G, "RMSE by year", not bad, ", ".join(bad) or f"{len(by)} model-years")
g = pd.DataFrame(res["global_trend"]).set_index("Year")
gm = panel.groupby("Year")["Rate (capped)"].mean()
check(G, "global mean trend", np.allclose(gm.values, g.loc[gm.index, "Mean"].values, atol=1e-3))
n_ctry = panel.drop_duplicates("Code")["Type"].eq("Country").sum()
check(G, "country / aggregate counts", n_ctry == d["n_countries"]
      and panel["Code"].nunique() == d["rows_after_drop"],
      f"{n_ctry} countries, {panel['Code'].nunique()} series")

# ======================================================================= D
G = "D. Rendered site"
try:
    from streamlit.testing.v1 import AppTest
except ImportError:
    AppTest = None
    check(G, "streamlit AppTest available", False, "pip install streamlit")


def page_text(at) -> str:
    parts = []
    for kind in ["markdown", "caption", "title", "header", "subheader", "info", "success",
                 "warning", "error", "code"]:
        parts += [str(e.value) for e in getattr(at, kind)]
    for e in at.metric:
        parts.append(f"{e.label} {e.value} {e.delta or ''}")
    for e in at.expander:
        parts.append(str(e.label))
    return "\n".join(parts)


def decode(v):
    """Plotly 6 stores numeric arrays as {'dtype': ..., 'bdata': base64}."""
    if isinstance(v, dict) and "bdata" in v:
        import base64
        arr = np.frombuffer(base64.b64decode(v["bdata"]), dtype=np.dtype(v["dtype"]))
        return arr.reshape(v["shape"]) .tolist() if "shape" in v and isinstance(v["shape"], list) \
            else arr.tolist()
    return v


def plotly_specs(at) -> list[dict]:
    out = []
    for el in at.get("plotly_chart"):
        try:
            spec = json.loads(el.proto.spec)
        except Exception:
            continue
        for tr in spec.get("data", []):
            for k in ("x", "y", "customdata"):
                if k in tr:
                    tr[k] = decode(tr[k])
        out.append(spec)
    return out


best = lb[~lb["Is baseline"].astype(bool)]["RMSE"].idxmin()
nv = lb[lb["Is baseline"].astype(bool)].iloc[0]
naive_wins = bool((lb[~lb["Is baseline"].astype(bool)]["RMSE"] > nv["RMSE"]).all())
# Claims the results contradict when the naive forecast beats every model.
FORBIDDEN = [r"\boutperform\w*\s+(the\s+)?na[iï]ve", r"\ball models\s+(significantly\s+)?"
             r"(outperform|beat)", r"\bbeats? the naive forecast by\b"] if naive_wins else []

if AppTest:
    texts = {}
    for page in PAGES:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180)
        at.run()
        if page != PAGES[0]:
            at.switch_page(page)
            at.run()
        name = Path(page).stem
        exc = [str(e.value) for e in at.exception]
        check(G, f"{name}: renders without errors", not exc, "; ".join(exc)[:300])
        txt = page_text(at)
        texts[name] = txt
        specs = plotly_specs(at)

        if name == "overview":
            mvals = {e.label: e.value for e in at.metric}
            check(G, "overview: series analysed", mvals.get("Series analysed") ==
                  str(d["rows_after_drop"]), str(mvals.get("Series analysed")))
            check(G, "overview: test forecasts", mvals.get("Test forecasts") ==
                  f"{sp['test_n']:,}", str(mvals.get("Test forecasts")))
            tile = next((e for e in at.metric if e.label == "Best model RMSE"), None)
            check(G, "overview: best model tile",
                  tile is not None and tile.value == f"{lb.loc[best, 'RMSE']:.3f} pp"
                  and tile.delta == best, f"{tile.value if tile else None} · "
                  f"{tile.delta if tile else None}")
            check(G, "overview: naive tile", mvals.get("Naive forecast RMSE") ==
                  f"{nv['RMSE']:.3f} pp", str(mvals.get("Naive forecast RMSE")))
            if naive_wins:
                check(G, "overview: states that naive beats every model",
                      "does better than every model" in txt)
            trend = [s for s in specs if any(t.get("name") == "Mean" for t in s.get("data", []))]
            if trend:
                ys = next(t for t in trend[0]["data"] if t.get("name") == "Mean")["y"]
                ys = ys if isinstance(ys, list) else None
                check(G, "overview: global trend chart data",
                      ys is not None and np.allclose(ys, g["Mean"].values),
                      f"{len(ys) if ys else 'binary'} points")
            else:
                check(G, "overview: global trend chart data", False, "chart not found")

        if name == "models" and not at.dataframe:
            check(G, "models: leaderboard shows every model and the baseline", False,
                  "no table rendered")
        elif name == "models":
            df = at.dataframe[0].value
            ok = len(df) == len(lb) and all(
                any(close(v, lb.loc[mn, "RMSE"], 1e-9) for v in df["RMSE"]) for mn in lb.index)
            check(G, "models: leaderboard shows every model and the baseline", ok,
                  f"{len(df)} rows")
            check(G, "models: leaderboard sorted with best model first",
                  df.iloc[0]["Model"] == best, str(df.iloc[0]["Model"]))
            bars = [s for s in specs if s.get("data") and s["data"][0].get("type") == "bar"
                    and set(s["data"][0].get("y", [])) >= set(lb.index)]
            if bars:
                xs = dict(zip(bars[0]["data"][0]["y"], bars[0]["data"][0]["x"]))
                check(G, "models: RMSE bar chart values",
                      all(close(xs[k], lb.loc[k, "RMSE"], 1e-9) for k in lb.index))
            else:
                check(G, "models: RMSE bar chart values", False, "chart not found")
            w = [s for s in specs if s.get("data") and s["data"][0].get("type") == "bar"
                 and "Random Forest" in s["data"][0].get("y", [])
                 and len(s["data"][0]["y"]) == 4]
            names = {"Elastic Net": "ElasticNet", "Random Forest": "RandomForest",
                     "XGBoost": "XGBoost", "SVR (RBF)": "SVR"}
            if w:
                xs = dict(zip(w[0]["data"][0]["y"], w[0]["data"][0]["x"]))
                check(G, "models: meta-learner weights chart",
                      all(close(xs[k], res["meta_weights"][v], 1e-9) for k, v in names.items()))
            else:
                check(G, "models: meta-learner weights chart", False, "chart not found")

        if name == "method":
            for label, s in [("raw rows", f"{d['raw_rows']} rows"),
                             ("missing cells", f"{d['missing_cells']:,}"),
                             ("missing share", f"{d['missing_pct']:.1f}%"),
                             ("series kept", f"{d['rows_after_drop']} series kept"),
                             ("features", f"{f['n_features']} features"),
                             ("train/test", f"{sp['train_n']:,} / {sp['test_n']:,}"),
                             ("Q", f"{sp['Q']:.4f}"),
                             ("outliers", f"{d['outliers_detected']} outlier series")]:
                check(G, f"method: shows {label}", s in txt, s)

        if name == "explore":
            check(G, "explore: default countries plotted",
                  any(len(s.get("data", [])) >= 4 for s in specs), f"{len(specs)} charts")

    alltxt = "\n".join(texts.values())
    for pat in FORBIDDEN:
        hits = re.findall(pat, alltxt, flags=re.I)
        check(G, f"no contradicted claim /{pat}/", not hits, ", ".join(hits))

# Source files must not hard-code results.
src = "\n".join(p.read_text(encoding="utf-8") for p in [ROOT / "app.py", *(ROOT / "dashboard")
                                                         .glob("*.py")])
literals = sorted({f"{v:.4f}" for v in lb[["RMSE", "MAE", "R2", "MASE"]].to_numpy().ravel()}
                  | {f"{v:.3f}" for v in lb[["RMSE", "R2"]].to_numpy().ravel()})
found = [s for s in literals if s in src]
check("D. Rendered site", "no hard-coded metric values in the app source", not found,
      ", ".join(found))

# ======================================================================= report
passed = sum(c["status"] == "PASS" for c in checks)
failed = [c for c in checks if c["status"] == "FAIL"]
skipped = sum(c["status"] == "SKIP" for c in checks)
report = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "passed": passed, "failed": len(failed), "skipped": skipped,
          "total": passed + len(failed), "checks": checks}
(DATA / "verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

width = max(len(c["check"]) for c in checks)
group = None
for c in checks:
    if c["group"] != group:
        group = c["group"]
        print(f"\n{group}")
    print(f"  [{c['status']}] {c['check']:<{width}}  {c['detail']}")
print(f"\n{passed} passed, {len(failed)} failed, {skipped} skipped")
sys.exit(1 if failed else 0)
