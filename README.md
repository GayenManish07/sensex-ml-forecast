# sensex-ml-forecast — BSE SENSEX Closing Price Analysis with Classical ML

[![Course](https://img.shields.io/badge/Course-DSE%20315%20%28Data%20Science%20in%20Practice%29-2b6cb0)](#project-overview)
[![Python](https://img.shields.io/badge/Python-3.10-3776ab)](#quickstart--reproduction)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.2.2-f7931e)](#classical-ml-model-comparison)
[![Market Data](https://img.shields.io/badge/Data-Yahoo%20Finance%20%7C%20BSE%20SENSEX%20%2830%29-16a34a)](#dataset--feature-summary)
[![Best Out-of-Time R²](https://img.shields.io/badge/Best%20Forward%20R%C2%B2-0.7312%20%28HDFCBANK.BO%29-0f766e)](#2-chronological-out-of-time-evaluation-octnov-2023)

An end-to-end empirical study of **next-day closing price prediction** for Indian blue-chip equities (BSE SENSEX constituents) using **classical machine learning regressors** (`Ridge`, `RandomForestRegressor`, and `AdaBoostRegressor`) trained on daily OHLCV market data enriched with macroeconomic and index indicators (`^NSEI`, `GOLD`, `CL=F`, `USDINR=X`).

> **Course Project Context:** DSE 315 (*Data Science in Practice*) — **Team:** *Modern Day Brokers* (**Manish Gayen** `21161` & **Srijan Pradhan** `21273`)  
> **Primary Artifact:** [`DSE315_Project_MG_21161_SP_21273.ipynb`](DSE315_Project_MG_21161_SP_21273.ipynb) (44 cells, preserved verbatim with saved Google Colab execution outputs)

---

## Project Overview

Predicting equity closing prices is challenging because financial time series are non-stationary, strongly autocorrelated, and sensitive to macroeconomic shocks. This project constructs a reproducible classical ML workflow for Indian stock market analysis:

1. **Universe Discovery via Web Scraping:** Scrapes all **30 BSE SENSEX constituent tickers** (`.BO` symbols, ticker numbers, company names, and sectors) from Wikipedia into `table1.csv`.
2. **Exploratory Benchmark Comparison:** Compares individual BSE stock trajectories and daily/cumulative percentage returns (`RELIANCE.BO`, `INFY.BO`) against the NIFTY 50 index (`^NSEI`).
3. **Multi-Source Feature Assembly:** Merges daily equity OHLCV series from Yahoo Finance (`yfinance`) with external macro indicators — Barrick Gold equity proxy (`GOLD`), WTI Crude Oil futures (`CL=F`), USD/INR exchange rate (`USDINR=X`), and NIFTY 50 (`^NSEI`) — to predict next-day closing price (`NEXT CLOSE = Close.shift(-1)`).
4. **Hyperparameter Tuning & Model Selection:** Runs 3-fold `GridSearchCV` across **Ridge Regression**, **Random Forest**, and **AdaBoost** regressors on 5 major SENSEX equities (`AXISBANK.BO`, `SBIN.BO`, `RELIANCE.BO`, `TCS.BO`, `HDFCBANK.BO`).
5. **Chronological Out-of-Time Testing:** Evaluates tuned Ridge models on strictly forward future windows (`2023-10-01` to `2023-10-31` and `2023-10-01` to `2023-11-24`), revealing both realistic predictive performance (`R²` up to **0.7312** on `HDFCBANK.BO`) and critical numerical solver sensitivities when features are unscaled.

---

## End-to-End Pipeline Architecture

![End-to-End Classical ML Pipeline Architecture](assets/pipeline-architecture.png)

For detailed architecture diagrams, runtime data alignment sequence flow, and function lineage across notebook cells, see [docs/architecture.md](docs/architecture.md).

---

## Dataset & Feature Summary

All historical market data is pulled dynamically at daily (`1d`) granularity via `yfinance` (`0.2.32`). Missing rows caused by Indian vs. U.S. exchange holiday mismatches and the 1-day forward target shift are removed via inner calendar-date intersection (`dropna()`).

| Category | Ticker / Column | Description | Typical Scale / Role |
| :--- | :--- | :--- | :--- |
| **Scraped Universe** | 30 `.BO` tickers | BSE SENSEX constituents scraped from Wikipedia (`table1.csv`) | Banking, IT, Energy, FMCG, Auto, Pharma |
| **Modeled Equities** | `AXISBANK.BO`, `SBIN.BO`, `RELIANCE.BO`, `TCS.BO`, `HDFCBANK.BO` | Core NSE/BSE blue chips with saved GridSearch & forward test runs (`INFY.BO` plotted in EDA; modeling cells unexecuted) | ~450 – 3,880 INR |
| **Equity OHLCV** | `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume` | Daily BSE OHLCV features (`High` & `Low` used in GridSearch; omitted in `test_data_real`) | Price in INR; Volume `10⁴–10⁶` |
| **Macro — Gold Proxy** | `GOLD` (`Adj Close`) | Barrick Gold Corp. equity (Yahoo ticker `GOLD`, not spot futures `GC=F`) | ~11 – 18 USD |
| **Macro — Crude Oil** | `CL=F` (`Adj Close`) | WTI Crude Oil front-month futures (`Crude Oil`) | ~46 – 94 USD/bbl |
| **Macro — FX Rate** | `USDINR=X` (`Adj Close`) | USD to INR exchange rate (`EXCHANGE_RATE`) | ~68 – 85 INR/USD |
| **Market Benchmark** | `^NSEI` (`Adj Close`) | NIFTY 50 index (`NSE`; included in select cells, ablated in `HDFCBANK.BO`) | ~8,192 – 19,812 pts |
| **Prediction Target** | `NEXT CLOSE` | `Close.shift(-1)` — next trading day's BSE closing price | Continuous regression target (INR) |

> **Important Date-Span Nuance:** In Cells 19, 23, 26, and 29 (`AXISBANK.BO`, `SBIN.BO`, `RELIANCE.BO`, `TCS.BO`), `gridsearch_on_train` downloaded `^NSEI` using global `start_date='2022-01-01'` and `end_date='2023-01-01'`, which intersected with `dropna()` to yield **238 trading days (2022 only)**. Cell 35 (`HDFCBANK.BO`, without `NSE`) used the full **1,597 trading days (`2017-01-03` to `2023-09-28`)**. See [docs/data-and-features.md](docs/data-and-features.md) for complete correlation tables and dataset details.

---

## Classical ML Model Comparison

### 1. 3-Fold `GridSearchCV` Holdout Benchmark (80/20 Random Split)

Each stock was evaluated across **Ridge Regression**, **Random Forest**, and **AdaBoost** using 3-fold `GridSearchCV` optimizing `neg_mean_squared_error`. **Ridge Regression achieved the lowest MSE and highest R² on all 5 BSE SENSEX stocks.**

| Stock | Aligned Window (Rows) | Features | Ridge MSE / R² | Random Forest MSE / R² | AdaBoost MSE / R² | Best Model |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`HDFCBANK.BO`** | 2017–2023 (1,597) | 9 (no NSE) | **274.40 / 0.9963** | 320.25 / 0.9957 | 375.52 / 0.9950 | **Ridge** (`alpha=10.0, auto`) |
| **`TCS.BO`** | 2022 (238) | 10 (+NSE) | **1,410.79 / 0.9808** | 1,739.41 / 0.9764 | 2,143.05 / 0.9709 | **Ridge** (`alpha=0.1, lsqr`) |
| **`SBIN.BO`** | 2022 (238) | 10 (+NSE) | **57.69 / 0.9754** | 66.00 / 0.9718 | 80.44 / 0.9657 | **Ridge** (`alpha=1.0, sag`) |
| **`AXISBANK.BO`** | 2022 (238) | 10 (+NSE) | **304.08 / 0.9580** | 344.83 / 0.9524 | 354.98 / 0.9510 | **Ridge** (`alpha=1e-6, sag`) |
| **`RELIANCE.BO`** | 2022 (238) | 10 (+NSE) | **983.53 / 0.9288** | 1,232.36 / 0.9108 | 1,156.09 / 0.9164 | **Ridge** (`alpha=0.001, lsqr`) |

*(Note: Because `train_test_split(..., shuffle=True)` randomly mixes adjacent trading days across train/test splits, random-split R² values (`0.91–0.996`) are optimistic compared to strict chronological forward testing below.)*

### 2. Chronological Out-of-Time Evaluation (Oct–Nov 2023)

Using `test_data_real`, tuned Ridge models were retrained on historical data through `2023-09-30` and tested strictly forward in time on October–November 2023:

| Stock (Notebook Cell) | Train Span (Rows) | Test Span (Rows) | Ridge Solver & `alpha` | Train R² | Test MSE | Derived RMSE (INR) | Test R² | Status / Takeaway |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`HDFCBANK.BO`** (Cell 36) | 2017-01 – 2023-09 (1,597) | Oct–Nov 2023 (35) | `auto`, `10.0` (7 feat) | 0.9957 | **137.01** | **11.71** | **0.7312** | **Best valid forward forecast** |
| **`HDFCBANK.BO`** (Cell 37) | 2017-01 – 2023-09 (1,597) | Oct–Nov 2023 (35) | `auto`, `10.0` (8 feat +NSE) | 0.9957 | 137.39 | 11.72 | 0.7305 | Adding `NSE` yields negligible change (`-0.0007 R²`) |
| **`TCS.BO`** (Cell 30) | 2017-01 – 2023-09 | Oct 2023 (18) | `lsqr`, `0.1` (7 feat) | 0.9977 | 3,034.35 | 55.08 | **0.6679** | Strong tracking on ~3,500 INR stock |
| **`RELIANCE.BO`** (Cell 27) | 2019-01 – 2023-09 | Oct 2023 (18) | `sparse_cg`, `0.001` (7 feat) | 0.9942 | 605.08 | 24.60 | **0.5057** | Captures downward Oct 2023 move with 1-day lag |
| **`AXISBANK.BO`** (Cell 38) | 2017-01 – 2023-09 (1,595) | Oct–Nov 2023 (35) | `auto`, `1e-6` (7 feat) | 0.9928 | 219.84 | 14.83 | **0.4026** | Converged cleanly once `sag` → `auto` |
| **`SBIN.BO`** (Cell 24) | 2019-01 – 2023-09 | Oct 2023 (18) | `sag`, `1.0` (7 feat) | 0.3460 | 14,499.98 | 120.42 | -73.1956 | Unscaled `sag` failed to converge (`ConvergenceWarning`) |
| **`AXISBANK.BO`** (Cell 21/31) | 2019-01 – 2023-09 (1,120) | Oct 2023 (18) | `sag`, `1e-6` (7 feat) | 0.0262 | 74,753.19 | 273.41 | -257.1093 | Unscaled `sag` collapsed; resolved in Cell 38 |

> **Excluded Leaked Runs:** Cell 39 (`AXISBANK.BO`, `R² = 0.9998`) and Cell 43 (single-letter US tickers `'H','D','F','C','B','A'`, `R² = 0.996–0.99996`) predicted **same-day `Close`** from contemporaneous `Adj Close`/OHLC features rather than `NEXT CLOSE`. They are intentionally excluded from the valid leaderboard above and analyzed transparently in [docs/experiments-and-results.md](docs/experiments-and-results.md) and [docs/code-walkthrough.md](docs/code-walkthrough.md).

---

## Visual Highlights

### 1. Exploratory Market Divergence (`INFY.BO` vs. NIFTY 50)
![Infosys vs NIFTY 50 Cumulative Percentage Change (2022)](assets/infy-vs-nifty-cumulative-change.png)
*Cumulative percentage return from Jan 2022 (`Cell 41`): `INFY.BO` experienced a sustained drawdown reaching roughly `-28%` before ending near `-20%`, while `^NSEI` recovered to `+3%`, motivating stock-specific modeling rather than pure index tracking.*

### 2. Long-Horizon Training Fit (`HDFCBANK.BO`, 2017–2023)
![HDFC Bank Actual vs Predicted Close Price on Training Set](assets/hdfcbank-train-fit.png)
*Ridge Regression (`alpha=10.0`, `solver='auto'`, `Cell 36`) fit across 1,597 aligned trading days (`2017-01-03` to `2023-09-28`), achieving train `MSE = 348.58` and `R² = 0.9957` across both the March 2020 drawdown and post-2021 expansion.*

### 3. Best Chronological Out-of-Time Forecast (`HDFCBANK.BO`, Oct–Nov 2023)
![HDFC Bank Actual vs Predicted Close Price on Out-of-Time Test Set](assets/hdfcbank-test-forecast.png)
*Forward 35-trading-day evaluation (`2023-10-01` to `2023-11-24`, `Cell 36`): Ridge Regression attains `MSE = 137.01` (`RMSE ≈ 11.71 INR`) and `R² = 0.7312`, closely tracking the October pullback and November rebound with characteristic 1-day persistence lag.*

See all 6 extracted benchmark and EDA plots in [docs/experiments-and-results.md](docs/experiments-and-results.md).

---

## Key Technical Takeaways & Honest Caveats

- **Linear Regularization Beats Tree Ensembles on Price Levels:** Across all 5 stocks, `Ridge` outperformed both `RandomForestRegressor` and `AdaBoostRegressor` because next-day closing prices have a near-linear relationship with current-day `Close` (`r = 0.938–0.998`) and can extrapolate smoothly beyond historical price highs (unlike tree leaves).
- **Feature Scaling Is Essential for Iterative Solvers:** Removing `StandardScaler` left raw `Volume` (`~10⁵–10⁶`) several orders of magnitude larger than prices (`~10²–10³`) and macro values (`~15–90`). Direct/Krylov solvers (`auto`, `lsqr`, `sparse_cg`) handled this cleanly, whereas `solver='sag'` failed to converge within `150–200` iterations (`R² = -257.11` on Axis Bank, `-73.20` on SBI).
- **Near-Random-Walk Lag:** Converged forward forecasts (`HDFCBANK.BO`, `TCS.BO`, `RELIANCE.BO`, `AXISBANK.BO`) visually exhibit a 1-day lag behind sharp turning points — consistent with classical regression relying predominantly on current-day `Close`/`Adj Close`.
- **Notebook Quirks Documented Transparently:** Abandoned Keras LSTM prototype (`ModuleNotFoundError: keras.wrappers` in Cell 17), unexecuted `INFY.BO` cells (Cells 33–34), Cell 19 global date-variable shadowing, and Cell 43's scalar-string iteration bug are cataloged in full in [docs/code-walkthrough.md](docs/code-walkthrough.md#4-technical-caveats-bugs--gotchas).

---

## Quickstart & Reproduction

### 1. Clone the Repository

```bash
git clone https://github.com/GayenManish07/sensex-ml-forecast.git
cd sensex-ml-forecast
```

### 2. Install Dependencies

The notebook was originally executed on **Google Colab (Python 3.10)**. Exact package versions observed in saved cell outputs:

```bash
pip install "numpy==1.23.5" "pandas==1.5.3" "scikit-learn==1.2.2" "matplotlib" \
            "yfinance==0.2.32" "requests==2.31.0" "beautifulsoup4==4.11.2" \
            "pandas-datareader" "html-table-parser-python3==0.3.1" "scikeras==0.12.0"
```

> **Compatibility Note:** `scikit-learn==1.2.2` is recommended if re-running cells verbatim because `RandomForestRegressor(max_features='auto')` was removed in `scikit-learn>=1.3`. Internet access is required for Wikipedia scraping and `yfinance` API calls.

### 3. Open the Notebook

```bash
jupyter notebook DSE315_Project_MG_21161_SP_21273.ipynb
```

For cell-by-cell execution order and caveats to watch out for when re-running, consult [docs/experiments-and-results.md](docs/experiments-and-results.md#6-reproduction-guide).

---

## Repository Structure

```text
sensex-ml-forecast/
├── DSE315_Project_MG_21161_SP_21273.ipynb   # Original 44-cell Colab notebook (untouched)
├── LICENSE                                  # MIT License
├── README.md                                # Project showcase & high-level summary
├── assets/                                  # Custom architecture diagrams + 6 notebook result plots
│   ├── pipeline-architecture.png            # End-to-end classical ML pipeline diagram
│   ├── data-alignment-flow.png              # Runtime data ingestion & calendar alignment sequence
│   ├── notebook-lineage.png                 # gridsearch_on_train() & test_data_real() version evolution
│   ├── hdfcbank-ridge-gridsearch-scatter.png
│   ├── hdfcbank-test-forecast.png
│   ├── hdfcbank-train-fit.png
│   ├── infy-vs-nifty-cumulative-change.png
│   ├── reliance-vs-nifty-pct-change.png
│   └── tcs-test-forecast.png
└── docs/                                    # Deep recall documentation suite
    ├── architecture.md                      # Pipeline design, dataflow diagrams & cell lineage
    ├── data-and-features.md                 # Scraped tickers, macro sources, correlations & splits
    ├── models-and-methodology.md            # Ridge, RF, AdaBoost math, grids & metrics
    ├── code-walkthrough.md                  # Complete 44-cell walkthrough & caveats register
    └── experiments-and-results.md           # Full benchmark tables, all 6 charts & repro guide
```

---

## Documentation Index

| Document | Purpose |
| :--- | :--- |
| **[docs/architecture.md](docs/architecture.md)** | End-to-end workflow diagrams, repository layout, notebook execution topology, and function evolution across cells. |
| **[docs/data-and-features.md](docs/data-and-features.md)** | Full 30-stock BSE SENSEX universe, `yfinance` market & macro series, exact date ranges & row counts, correlation matrices, and split strategies. |
| **[docs/models-and-methodology.md](docs/models-and-methodology.md)** | Mathematical formulations and scikit-learn configurations for Ridge, Random Forest, AdaBoost, commented baselines, LSTM prototype, scaling effects, and metrics. |
| **[docs/code-walkthrough.md](docs/code-walkthrough.md)** | Complete cell-by-cell guide (Cells 0–43), helper function catalog, exact package dependencies, and an honest technical caveats & gotchas register. |
| **[docs/experiments-and-results.md](docs/experiments-and-results.md)** | Every quantitative result from GridSearchCV and chronological tests, NSE ablation, leaked-run diagnostics, all 6 extracted visuals, and reproduction steps. |

---

## License

This repository's code, notebook, and documentation are released under the **MIT License** — see [`LICENSE`](LICENSE) for details. Copying, modification, and reuse are permitted with attribution. Market and constituent data retrieved from Yahoo Finance (`yfinance`) and Wikipedia remain subject to their respective terms of use.
