"""Phase 1: honest rolling-origin evaluation against baselines.

Usage (from the repo root):
    python scripts/run_evaluation.py                 # h=1, test years 2010-2024
    python scripts/run_evaluation.py --horizon 2
    python scripts/run_evaluation.py --tune          # time-aware tuning at every origin (slower)

Writes CSVs to results/h{horizon}/.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from unemployment import (bootstrap_skill_ci, default_models, diebold_mariano,  # noqa: E402
                          load_panel, make_supervised, rolling_origin, summarise)

BASELINE = "Naive (last value)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--start", type=int, default=2010)
    ap.add_argument("--end", type=int, default=2024)
    ap.add_argument("--lags", type=int, default=3)
    ap.add_argument("--tune", action="store_true")
    args = ap.parse_args()

    out = ROOT / "results" / f"h{args.horizon}"
    out.mkdir(parents=True, exist_ok=True)

    panel = load_panel()
    sup = make_supervised(panel, n_lags=args.lags, horizon=args.horizon)
    print(f"Countries: {panel['Code'].nunique()} (aggregates removed) | "
          f"supervised rows: {len(sup)} | horizon: {args.horizon}")

    models = default_models(args.horizon, tune=args.tune)
    preds = rolling_origin(panel, sup, models, range(args.start, args.end + 1), args.horizon)
    preds.to_csv(out / "predictions.csv", index=False)

    overall = summarise(preds, BASELINE)
    dm = pd.DataFrame([diebold_mariano(preds, m, BASELINE, args.horizon)
                       for m in overall["Model"] if m != BASELINE])
    ci = pd.DataFrame([(m, *bootstrap_skill_ci(preds, m, BASELINE))
                       for m in overall["Model"] if m != BASELINE],
                      columns=["Model", "Skill_CI_low", "Skill_CI_high"])
    overall = overall.merge(dm[["Model", "DM_stat", "p_value"]], on="Model", how="left") \
                     .merge(ci, on="Model", how="left")

    by_year = summarise(preds, BASELINE, by="Year")
    pivot = by_year.pivot(index="Year", columns="Model", values="Skill_vs_Naive")

    overall.to_csv(out / "metrics_overall.csv", index=False)
    by_year.to_csv(out / "metrics_by_year.csv", index=False)

    pd.set_option("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.4f}".format)
    print(f"\n=== Overall, test years {args.start}-{args.end} (Skill > 0 means beats naive) ===")
    print(overall.drop(columns="n").to_string(index=False))
    print("\n=== RMSE skill vs naive, by test year ===")
    print(pivot.to_string())
    print(f"\nSaved to {out}")


if __name__ == "__main__":
    main()
