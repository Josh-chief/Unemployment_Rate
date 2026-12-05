---
title: Unemployment
emoji: 📊
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.52.2"
python_version: "3.10"
app_file: app.py
pinned: false
---

# Can machine learning beat "same as last year"? Forecasting unemployment across 187 countries

**An empirical comparison of machine learning and statistical baselines for early prediction of national unemployment rates, evaluated by rolling-origin backtesting from 2010 to 2024.**

Joshua Ngumi · Strathmore University · Thesis project
Live dashboard: [huggingface.co/spaces/joshif/Unemployment](https://huggingface.co/spaces/joshif/Unemployment)

---

## Summary

Studies that apply machine learning to unemployment often report an R² above 0.9. This project shows why that number misleads. National unemployment is highly persistent, so a model that copies last year's value already explains most of the variance. The real question is whether a model adds anything beyond that copy.

This repository answers that question with a deliberately strict protocol:

- 187 countries, taken from the World Bank / ILO modelled unemployment series (`SL.UEM.TOTL.ZS`, 1991–2024)
- 15 out-of-sample test years
- 2,796 forecasts per model
- every model refitted at every forecast origin
- results tested for significance with methods that respect cross-country correlation

## Key findings

1. **Over the full period, no model significantly beats the naive forecast.** The best pooled model (Elastic Net on the one-year change) improves RMSE by **1.3%**. Its 95% country-cluster bootstrap interval is [−2.1%, +4.9%], and the Diebold–Mariano p-value is 0.76.
2. **The ML models' skill depends on the economic regime, and the full-period average hides this.** In calm years (2015–2019) the change-target pooled models beat the naive forecast by **9–21% RMSE** every year. In the 2021 rebound they lose by **29–37%**, because they extrapolate momentum learned in normal years into a reversal.
3. **Classical per-country baselines do worse than the naive forecast, and the difference is significant.** Country-specific AR(1) loses 16% and drift loses 7% (both p < 0.001). Unemployment behaves close to a random walk at an annual frequency, and fitting a separate model to each short national series adds noise.
4. **Predicting the change works better than predicting the level.** Over the full period, a pooled model that predicts Δrate and adds it back to the last value has lower RMSE than the same model predicting the level, at both horizons. It also wins in most individual test years. A level target mostly teaches the model to reproduce `Lag_1`.
5. **The original modelling pipeline overstated performance.** The first version of this work reported R² = 0.94 for a stacked ensemble. It also had MASE = 1.44, so it was worse than the naive forecast. The inflation came from capping the target (winsorising), keeping regional aggregates as if they were countries, and evaluating on a single window. All three are corrected here; see [Methodological corrections](#methodological-corrections).

![RMSE skill over the naive forecast by test year](results/figures/skill_by_year_h1.png)

## Results

### One year ahead (h = 1), test years 2010–2024

| Model | RMSE | MAE | MASE | Skill vs naive | 95% CI (cluster bootstrap) | DM p-value |
|---|---:|---:|---:|---:|---|---:|
| Elastic Net (change) | **0.983** | **0.586** | **0.984** | **+1.3%** | [−2.1%, +4.9%] | 0.76 |
| Elastic Net (level) | 0.983 | 0.590 | 0.990 | +1.2% | [−2.1%, +4.8%] | 0.77 |
| Random Forest (change) | 0.995 | 0.598 | 1.004 | +0.0% | [−3.6%, +3.6%] | 0.99 |
| *Naive (last value)* | *0.995* | *0.596* | *1.000* | — | — | — |
| XGBoost (change) | 0.996 | 0.588 | 0.988 | −0.1% | [−3.2%, +2.7%] | 0.99 |
| XGBoost (level) | 1.005 | 0.609 | 1.023 | −1.0% | [−4.5%, +2.1%] | 0.81 |
| Drift (10-year) | 1.070 | 0.658 | 1.104 | −7.4% | [−9.3%, −5.5%] | <0.001 |
| AR(1) per country | 1.152 | 0.713 | 1.198 | −15.8% | [−23.4%, −9.2%] | <0.001 |

### Two years ahead (h = 2)

| Model | RMSE | Skill vs naive | 95% CI | DM p-value |
|---|---:|---:|---|---:|
| Elastic Net (change) | **1.611** | **+0.5%** | [−2.1%, +2.9%] | 0.88 |
| *Naive (last value)* | *1.619* | — | — | — |
| Random Forest (change) | 1.626 | −0.4% | [−4.0%, +2.7%] | 0.92 |
| XGBoost (change) | 1.629 | −0.6% | [−4.0%, +2.3%] | 0.87 |
| Drift (10-year) | 1.825 | −12.7% | [−15.5%, −9.7%] | <0.001 |
| AR(1) per country | 1.953 | −20.6% | [−31.9%, −11.1%] | <0.001 |

At two years ahead the regime pattern is the same, and the worst year moves from 2021 to 2022. Full per-year tables are in [results/h1/metrics_by_year.csv](results/h1/metrics_by_year.csv) and [results/h2/metrics_by_year.csv](results/h2/metrics_by_year.csv). Every individual forecast is saved in `results/h*/predictions.csv`.

Units: RMSE and MAE are in percentage points of the labour force. Skill is `1 − RMSE_model / RMSE_naive`, so a positive value means the model beats the naive forecast. MASE is scaled by the naive forecast's MAE on the same test rows.

## Methodology

### Forecasting task

For each test year *T* and horizon *h* ∈ {1, 2}, every model is trained only on information available at the origin year *T − h*. It then forecasts the unemployment rate of every country in year *T*. The origin moves forward one year at a time from 2010 to 2024. This produces 15 genuinely out-of-sample years that include calm periods, the euro-area crisis tail, COVID-19 and the recovery after it.

### Models

| Family | Model | Description |
|---|---|---|
| Benchmarks | Naive | Last observed value (random walk) |
| | Drift | Last value plus the country's mean yearly change over the last 10 years |
| | AR(1) per country | Separate OLS AR(1) for each country, iterated *h* steps, with the coefficient clipped to [−1, 1] |
| Pooled ML | Elastic Net, Random Forest, XGBoost | One global model fitted across all countries |

The pooled models use three lags of the rate and two lagged differences as features. Each is fitted twice, once with a **change** target and once with a **level** target, so the effect of the target choice can be measured directly. With `--tune`, hyperparameters are re-selected at every origin by expanding-window cross-validation blocked by year. The validation folds use only years before the origin.

### Statistical inference

Forecasts for different countries in the same year are not independent, because COVID-19 hit them all at once. The tests below are designed with that in mind.

- **Diebold–Mariano test with the Harvey–Leybourne–Newbold small-sample correction.** The squared-error loss differential is first averaged across countries within each year. The test then runs on the resulting series of 15 yearly values, which is conservative.
- **Country-cluster bootstrap** for the RMSE skill. Whole countries are resampled 2,000 times, which keeps each country's full forecast history together.

### Methodological corrections

Each item below fixes a problem found in the first version of the analysis. Each one inflated the apparent performance of ML.

| Problem in the original pipeline | Effect | Correction |
|---|---|---|
| Target winsorised to the 5th/95th percentile | Changed the ground truth the models were scored against (e.g. South Africa 2024: 33.2% → 17.4%) | The target is never capped |
| 49 World Bank aggregates (World, SSA, IDA, …) kept as rows | Weighted averages of countries counted as extra observations | Aggregates removed, leaving 187 countries |
| Edge gaps back-filled with flat lines | Invented history before a series begins | Only interior gaps are interpolated |
| Single 2020–2024 holdout | One window dominated by one shock | Rolling origin over 15 years |
| R² as the headline metric | Rewards persistence, not forecasting skill | Skill vs naive, MASE, DM test, bootstrap CI |
| Rolling mean, rolling std and YoY features | Exact functions of the lags, so no new information | Dropped |

## Reproducing the results

```bash
git clone https://github.com/Josh-chief/Unemployment_Rate.git
cd Unemployment_Rate
pip install -r requirements-analysis.txt

python scripts/run_evaluation.py                # h = 1, test years 2010–2024
python scripts/run_evaluation.py --horizon 2    # h = 2
python scripts/run_evaluation.py --tune         # re-tune hyperparameters at every origin (slower)
```

Options: `--start`, `--end` (test-year range) and `--lags` (number of lags, default 3). Outputs are written to `results/h{horizon}/`. Random seeds are fixed (`seed=42` for the models, `seed=0` for the bootstrap).

The pipeline is a small importable package, so new models can be compared under exactly the same protocol:

```python
import sys; sys.path.insert(0, "src")
from unemployment import load_panel, make_supervised, default_models, rolling_origin, summarise

panel = load_panel()                                  # long panel, aggregates removed
sup = make_supervised(panel, n_lags=3, horizon=1)     # lag/diff features with leakage-safe origins
preds = rolling_origin(panel, sup, default_models(), range(2010, 2025))
print(summarise(preds))
```

Any object that implements `fit(train_sup, panel_upto_origin)` and `predict(test_sup)` can be added to the model list.

## Repository structure

```
src/unemployment/
  data.py         Loading, aggregate removal, interior-only interpolation
  features.py     Leakage-safe lag/diff features; level and change targets
  models.py       Naive, Drift, AR(1), pooled ML with year-blocked tuning
  evaluate.py     Rolling origin, metrics, Diebold–Mariano, cluster bootstrap
scripts/
  run_evaluation.py   Command-line entry point for the full experiment
results/
  h1/, h2/            Predictions and metrics for each horizon
  figures/            Figures generated from the results
Unemployment_Rates.ipynb   Thesis notebook: CRISP-DM data understanding, EDA, original models
app.py, dashboard/         Streamlit dashboard (deployed on Hugging Face Spaces)
dashboard_data/            Notebook results the dashboard displays (built, then verified)
scripts/build_dashboard_data.py   Rebuilds dashboard_data/ from the notebook's pipeline and saved models
scripts/verify_dashboard.py       Checks the dashboard against the notebook
Unemployment_Rate_Dataset.csv   World Bank WDI extract, SL.UEM.TOTL.ZS
```

## Dashboard

The [live dashboard](https://huggingface.co/spaces/joshif/Unemployment) shows no hand-typed numbers. After re-running the notebook:

```bash
python scripts/build_dashboard_data.py   # repeats the notebook's preparation, loads its saved models, writes dashboard_data/
python scripts/verify_dashboard.py       # compares the site with the notebook's outputs, artefacts and rendered pages
streamlit run app.py
```

`verify_dashboard.py` exits non-zero if any number on the site disagrees with the notebook. The result is shown on the site's About page.

## Limitations

These are stated plainly because they define where the next contribution lies.

- **The target is itself a model output.** The ILO "modelled estimates" are smoothed and revised. Part of the naive forecast's strength may be an artifact of that smoothing, so results on national labour-force-survey data could differ.
- **The features are univariate.** Only each country's own unemployment history is used. Macro covariates (GDP growth, inflation, labour-force participation) and real-time vintages are not yet included.
- **Interior interpolation is applied to the full panel before splitting.** A gap just before an origin can therefore be filled using an observation from after it. This affects few rows, but it is a small look-ahead that a strictly real-time design would remove.
- **Statistical power is limited by the number of years.** The DM test uses 15 yearly observations, so effects of around 1% RMSE cannot be detected even if they exist.
- **The dashboard presents the notebook's original pipeline.** It shows the notebook's results (with percentile capping, aggregates and the single 2020–2024 holdout), adds the naive forecast on the same test rows, and states these limitations on its Method page. The rolling-origin results above are not yet shown in the dashboard.

## Open questions and collaboration

The regime-dependence result suggests several directions that would benefit from input from researchers in forecasting, labour economics and development statistics:

1. **Regime-aware combination.** Can a combination that switches between the ML and naive forecasts based on a shock indicator (such as a GDP-nowcast surprise or a global volatility index) keep the gains of calm years and avoid the losses of crisis years?
2. **Covariates and real-time data.** Do GDP and Okun's-law-type covariates, measured in real-time vintages, close the gap at turning points?
3. **Hierarchical and panel models.** Do partial-pooling approaches (Bayesian hierarchical AR, global–local models) outperform both fully pooled and per-country fits on short national series?
4. **Survey versus modelled data.** Does the ranking of methods change on ILOSTAT survey-based series for the subset of countries that have them?
5. **Heterogeneity.** Where does ML skill come from by income group and region, and is it concentrated in a few volatile economies?

Comments, critiques and collaboration proposals are welcome. Please open an issue on [GitHub](https://github.com/Josh-chief/Unemployment_Rate/issues).

## Citation

```bibtex
@misc{ngumi2026unemployment,
  author       = {Ngumi, Joshua},
  title        = {An Empirical Comparison of Machine Learning Models for Early Prediction
                  of Unemployment Rates Across Countries},
  year         = {2026},
  howpublished = {\url{https://github.com/Josh-chief/Unemployment_Rate}}
}
```

## Data

Data: World Bank, World Development Indicators, *Unemployment, total (% of total labor force) (modeled ILO estimate)*, indicator `SL.UEM.TOTL.ZS`, 1991–2024. The data is redistributed under the World Bank's CC BY 4.0 terms.
