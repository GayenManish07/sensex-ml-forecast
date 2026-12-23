# Experiments, Benchmark Results & Visual Analysis

This document consolidates **every saved quantitative metric** from `DSE315_Project_MG_21161_SP_21273.ipynb`, embeds all **6 extracted plots** from `assets/`, separates valid next-day forecasts from diagnostic/leaked runs, and provides step-by-step reproduction instructions.

---

## 1. Benchmark Summary — 3-Fold `GridSearchCV` Holdout (80/20 Random Split)

All five modeled BSE SENSEX equities were tuned across **Ridge Regression**, **AdaBoost Regressor**, and **Random Forest Regressor** using 3-fold `GridSearchCV` (`scoring='neg_mean_squared_error'`). **Ridge Regression ranked #1 on every stock.**

*(Note: `RMSE` is derived as $\sqrt{\text{MSE}}$ for INR interpretability; `MSE` and `R²` are exact saved notebook outputs.)*

| Stock (Cell) | Aligned Dates (Rows) | Features | Model | Exact MSE (INR²) | Derived RMSE (INR) | Exact R² | Winning Hyperparameters |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`HDFCBANK.BO`** (Cell 35) | 2017-01-03 – 2023-09-28 (1,597) | 9 (no NSE) | **Ridge** | **274.3998** | **16.57** | **0.996341** | `alpha=10.0, fit_intercept=True, max_iter=100, solver='auto'` |
| | | | Random Forest | 320.2527 | 17.90 | 0.995729 | `bootstrap=True, max_depth=None, max_features='sqrt', min_samples_leaf=4, min_samples_split=10, n_estimators=100` |
| | | | AdaBoost | 375.5160 | 19.38 | 0.994993 | `estimator=DT(max_depth=5), lr=0.01, loss='exponential', n_estimators=100, random_state=7` |
| **`TCS.BO`** (Cell 29) | 2022-01-03 – 2022-12-30 (238) | 10 (+NSE) | **Ridge** | **1,410.7918** | **37.56** | **0.980832** | `alpha=0.1, fit_intercept=True, max_iter=100, solver='lsqr'` |
| | | | Random Forest | 1,739.4104 | 41.71 | 0.976368 | `bootstrap=True, max_depth=30, max_features='sqrt', min_samples_leaf=2, min_samples_split=5, n_estimators=50` |
| | | | AdaBoost | 2,143.0541 | 46.29 | 0.970883 | `estimator=DT(max_depth=3), lr=0.1, loss='square', n_estimators=50, random_state=7` |
| **`SBIN.BO`** (Cell 23) | 2022-01-03 – 2022-12-30 (238) | 10 (+NSE) | **Ridge** | **57.6853** | **7.60** | **0.975371** | `alpha=1.0, fit_intercept=True, max_iter=200, solver='sag'` |
| | | | Random Forest | 66.0015 | 8.12 | 0.971821 | `bootstrap=True, max_depth=10, max_features='log2', min_samples_leaf=2, min_samples_split=2, n_estimators=100` |
| | | | AdaBoost | 80.4373 | 8.97 | 0.965657 | `estimator=DT(max_depth=5), lr=1.0, loss='exponential', n_estimators=100, random_state=7` |
| **`AXISBANK.BO`** (Cell 19) | 2022-01-03 – 2022-12-30 (238) | 10 (+NSE) | **Ridge** | **304.0783** | **17.44** | **0.958040** | `alpha=1e-6, fit_intercept=True, max_iter=200, solver='sag'` *(ConvergenceWarning)* |
| | | | Random Forest | 344.8284 | 18.57 | 0.952417 | `bootstrap=True, max_depth=10, max_features='log2', min_samples_leaf=1, min_samples_split=5, n_estimators=50` |
| | | | AdaBoost | 354.9828 | 18.84 | 0.951016 | `estimator=DT(max_depth=5), lr=0.1, loss='linear', n_estimators=50, random_state=7` |
| **`RELIANCE.BO`** (Cell 26) | 2022-01-03 – 2022-12-30 (238) | 10 (+NSE) | **Ridge** | **983.5282** | **31.36** | **0.928843** | `alpha=0.001, fit_intercept=True, max_iter=100, solver='lsqr'` |
| | | | AdaBoost | 1,156.0865 | 34.00 | 0.916359 | `estimator=DT(max_depth=3), lr=0.01, loss='exponential', n_estimators=50, random_state=7` |
| | | | Random Forest | 1,232.3634 | 35.11 | 0.910840 | `bootstrap=True, max_depth=20, max_features='log2', min_samples_leaf=2, min_samples_split=10, n_estimators=50` |

---

## 2. Chronological Out-of-Time Forward Evaluation (`test_data_real`)

Strict future evaluation where models fit historical data up to `2023-09-30` and predict unseen October–November 2023 trading days:

| Stock (Cell) | Train Span (Rows) | Test Span (Rows) | Model & Features | Train MSE / R² | Test MSE (INR²) | Derived Test RMSE (INR) | Test R² | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`HDFCBANK.BO`** (Cell 36) | 2017-01 – 2023-09 (1,597) | 2023-10-01 – 11-24 (35) | `Ridge(alpha=10.0, max_iter=100, solver='auto')`, 7 feat | 348.5769 / 0.995684 | **137.0088** | **11.71** | **0.731215** | **Best valid out-of-time run** (`nextdayprice = 1513.58`) |
| **`HDFCBANK.BO`** (Cell 37) | 2017-01 – 2023-09 (1,597) | 2023-10-01 – 11-24 (35) | `Ridge(alpha=10.0, max_iter=100, solver='auto')`, 8 feat (+NSE) | 348.4229 / 0.995686 | 137.3896 | 11.72 | 0.730468 | NSE ablation (`nextdayprice = 1514.78`) |
| **`TCS.BO`** (Cell 30) | 2017-01 – 2023-09 | 2023-10-01 – 10-31 (18) | `Ridge(alpha=0.1, max_iter=100, solver='lsqr')`, 7 feat | 1,605.2519 / 0.997685 | 3,034.3475 | 55.08 | **0.667921** | Strong tracking on ~3,504 INR mean test price |
| **`RELIANCE.BO`** (Cell 27) | 2019-01 – 2023-09 | 2023-10-01 – 10-31 (18) | `Ridge(alpha=0.001, max_iter=100, solver='sparse_cg')`, 7 feat | 1,476.3709 / 0.994172 | 605.0803 | 24.60 | **0.505740** | Mean test price ~2,308 INR (`std = 36.00`) |
| **`AXISBANK.BO`** (Cell 38) | 2017-01 – 2023-09 (1,595) | 2023-10-01 – 11-24 (35) | `Ridge(alpha=1e-6, max_iter=100, solver='auto')`, 7 feat | 164.0628 / 0.992762 | 219.8370 | 14.83 | **0.402638** | Converged cleanly once `sag` replaced by `auto` |
| **`SBIN.BO`** (Cell 24) | 2019-01 – 2023-09 | 2023-10-01 – 10-31 (18) | `Ridge(alpha=1.0, max_iter=150, solver='sag')`, 7 feat | 11,782.5989 / 0.346001 | 14,499.9781 | 120.42 | -73.195569 | Unscaled `sag` failed to converge (`ConvergenceWarning`) |
| **`AXISBANK.BO`** (Cell 21) | 2019-01 – 2023-09 (1,120) | 2023-10-01 – 10-31 (18) | `Ridge(alpha=1e-6, max_iter=200, solver='sag')`, 7 feat | 21,169.7129 / 0.026173 | 74,753.1865 | 273.41 | -257.109265 | Unscaled `sag` collapsed (`nextdayprice = 719.84`) |
| **`AXISBANK.BO`** (Cell 31) | 2019-01 – 2023-09 | 2023-10-01 – 10-31 (18) | `Ridge(alpha=1e-6, max_iter=200, solver='sag')`, 7 feat | 21,169.7127 / 0.026173 | 74,753.1865 | 273.41 | -257.109265 | Re-run after removing NSE download; identical failure |

### Ablation: Adding `NSE` (`^NSEI`) on `HDFCBANK.BO` (Cell 36 vs. Cell 37)

Comparing Cell 36 (7 features, no `NSE`) against Cell 37 (8 features, adding `^NSEI`) on the exact same 1,597-row train set and 35-row Oct–Nov 2023 test set:
- **Train MSE / R²:** `348.5769 / 0.995684` (no NSE) vs. `348.4229 / 0.995686` (+NSE) — tiny in-sample fit gain (`-0.154 MSE`).
- **Test MSE / R²:** `137.0088 / 0.731215` (no NSE) vs. `137.3896 / 0.730468` (+NSE) — slight out-of-time degradation (`+0.381 MSE`, `-0.00075 R²`).
- **Takeaway:** Current-day HDFC Bank OHLC prices already embed broad market information, so adding contemporaneous NIFTY 50 adds negligible marginal predictive power.

---

## 3. Diagnostic / Invalidated Leakage Runs (Separated for Transparency)

Two saved notebook blocks produced near-`1.0` R² values that **must not** be conflated with legitimate next-day forecasting because they predicted **same-day `Close`** from contemporaneous `Open`/`High`/`Low`/`Adj Close`:

### 3.1 Cell 39 (`AXISBANK.BO` — Stale Function Predicting Same-Day `Close`)
- **Dataset:** `2017-01-04` to `2023-09-29` (`1,595` train rows, 9 columns, **no `NEXT CLOSE` column**) → Oct–Nov 2023 (`35` test rows), with 1-day shifted macro series.
- **Saved Metrics:** Train `MSE = 0.0811`, `R² = 0.999996`; Test `MSE = 0.0984`, `R² = 0.999762`.
- **Root Cause:** Contemporaneous `Adj Close` equals `Close` on post-dividend dates, allowing `Ridge` to learn an identity mapping rather than forecasting tomorrow's price.

### 3.2 Cell 43 (Scalar-String Iteration Bug Over `'HDFCBANK.BO'` → NYSE Tickers `'H','D','F','C','B','A'`)
Passing `stockname='HDFCBANK.BO'` to `for symbol in stonks:` downloaded single-letter U.S. equities (`1,693` rows each, `2017-01-04` to `2023-09-29`, 80/20 random split, predicting same-day `Close` from 8 features including `Open`, `High`, `Low`, `Adj Close`) before crashing on `'N'`:

| Iter | Char (`symbol`) | Resolved NYSE Ticker (Price Range) | Ridge MSE / R² | Random Forest MSE / R² | AdaBoost MSE / R² |
| :-: | :---: | :--- | :---: | :---: | :---: |
| 1 | `'H'` | Hyatt Hotels (~$55 → $106) | `0.0444 / 0.999847` (`svd`) | `0.1613 / 0.999445` | `0.2283 / 0.999215` |
| 2 | `'D'` | Dominion Energy (~$76 → $45) | `0.1759 / 0.997660` (`auto`) | `0.2755 / 0.996335` | `0.3015 / 0.995990` |
| 3 | `'F'` | Ford Motor (~$13 → $12) | `0.0119 / 0.998861` (`svd`) | `0.0109 / 0.998964` | `0.0129 / 0.998767` |
| 4 | `'C'` | Citigroup (~$61 → $41) | `0.1758 / 0.998505` (`svd`) | `0.2386 / 0.997970` | `0.3046 / 0.997408` |
| 5 | `'B'` | Barnes Group (~$48 → $34) | `0.0771 / 0.999331` (`svd`) | `0.1264 / 0.998903` | `0.1761 / 0.998472` |
| 6 | `'A'` | Agilent Tech (~$47 → $112) | `0.0482 / 0.999959` (`auto`) | `0.1111 / 0.999904` | `0.2123 / 0.999817` |
| 7 | `'N'` | *Invalid / Delisted* | `ValueError: With n_samples=0...` | — | — |

---

## 4. Visual Analysis (All 6 Extracted Charts)

All six PNG visuals below were decoded read-only directly from saved `display_data` outputs in [`DSE315_Project_MG_21161_SP_21273.ipynb`](../DSE315_Project_MG_21161_SP_21273.ipynb).

### 4.1 Daily Volatility Comparison: `RELIANCE.BO` vs. NIFTY 50 (Cell 14)

![RELIANCE.BO vs NIFTY 50 Daily Percentage Change (2022)](../assets/reliance-vs-nifty-pct-change.png)

- **Observation:** Over calendar year 2022, `RELIANCE.BO` daily returns routinely swung between `-4%` and `+5.8%` (with a sharp July 2022 windfall-tax drop past `-7%`), roughly 2× the daily amplitude of the diversified NIFTY 50 index (`^NSEI`, mostly within `±2.5%`). This elevated single-stock volatility explains why Reliance posted the lowest 2022 `Close → NEXT CLOSE` correlation (`0.9375`) and lowest GridSearch `R²` (`0.9288`).

### 4.2 Cumulative Return Divergence: `INFY.BO` vs. NIFTY 50 (Cell 41)

![INFY.BO vs NIFTY 50 Cumulative Percentage Change (2022)](../assets/infy-vs-nifty-cumulative-change.png)

- **Observation:** Base-indexed to the first trading day of 2022, Infosys (`INFY.BO`) suffered an extended tech-sector drawdown down to `-28%` in September 2022 and ended near `-20%`, while `^NSEI` rallied back from `-13%` in June to finish near `+3%`. This divergence demonstrates why stock-specific modeling — rather than broad index replication — is necessary.

### 4.3 `GridSearchCV` Holdout Scatter: `HDFCBANK.BO` Ridge Regression (Cell 35)

![HDFC Bank Actual vs Predicted Scatter Plot for Ridge Regression](../assets/hdfcbank-ridge-gridsearch-scatter.png)

- **Observation:** Across the 320 random-holdout trading days (`20%` of `1,597` rows from 2017–2023), tuned `Ridge(alpha=10.0, solver='auto')` clusters tightly along the $y = x$ identity line (`MSE = 274.40`, `RMSE ≈ 16.57 INR`, `R² = 0.9963`), outperforming both Random Forest (`MSE = 320.25`) and AdaBoost (`MSE = 375.52`).

### 4.4 Multi-Year Training Fit: `HDFCBANK.BO` (2017–2023, Cell 36)

![HDFC Bank Historical Training Set Actual vs Predicted Close Price](../assets/hdfcbank-train-fit.png)

- **Observation:** Across 6.75 years of daily history (`1,597` aligned days), Ridge Regression tracks every major structural regime — steady 2017–2019 appreciation (`~600 → 1,300 INR`), the sharp March 2020 COVID-19 sell-off (`~765 INR`), and the 2021–2023 consolidation range (`1,300–1,700 INR`) — with `train MSE = 348.58` (`RMSE ≈ 18.67 INR`) and `train R² = 0.9957`.

### 4.5 Best Out-of-Time Forecast: `HDFCBANK.BO` (Oct–Nov 2023, Cell 36)

![HDFC Bank Out-of-Time Actual vs Predicted Close Price (Oct-Nov 2023)](../assets/hdfcbank-test-forecast.png)

- **Observation:** On 35 unseen future trading days (`2023-10-01` to `2023-11-24`), `Ridge(alpha=10.0, solver='auto')` achieves the project's strongest valid forward score: **`MSE = 137.01`** (`RMSE ≈ 11.71 INR`, `< 0.8%` of the ~1,507 INR mean price) and **`R² = 0.7312`**. Notice the classic 1-day phase lag on sharp reversals (e.g., the Oct 23–26 bottom around `1,463.50 INR`).

### 4.6 Cross-Sector Out-of-Time Forecast: `TCS.BO` (Oct 2023, Cell 30)

![TCS Out-of-Time Actual vs Predicted Close Price (Oct 2023)](../assets/tcs-test-forecast.png)

- **Observation:** Evaluated over 18 unseen trading days in October 2023 (`mean NEXT CLOSE = 3,503.79 INR`), `Ridge(alpha=0.1, solver='lsqr')` achieves **`MSE = 3,034.35`** (`RMSE ≈ 55.08 INR`, `~1.57%` of price) and **`R² = 0.6679`**. Predictions consistently track the October downtrend (`3,637 → 3,338 INR`) with a mild upward offset and 1-day lag during rapid drops.

---

## 5. Key Takeaways & Future Improvement Ideas

1. **Ridge Regression is the clear classical winner on daily price levels**, consistently beating both Random Forest and AdaBoost across all 5 SENSEX equities while extrapolating cleanly in forward testing.
2. **Always scale features inside a `scikit-learn` `Pipeline` (`make_pipeline(StandardScaler(), Ridge())`)** before running `GridSearchCV` — this eliminates the `Volume`-induced `sag` non-convergence bug (`R² = -257.11` → positive tracking) without leaking test statistics.
3. **Replace random splits with `TimeSeriesSplit` inside `GridSearchCV`** and evaluate against a **naive persistence baseline** ($\hat{C}_{t+1} = C_t$) and **predicting daily log returns** ($\log(C_{t+1}/C_t)$) rather than non-stationary raw price levels.
4. **Fix ticker & data-hygiene quirks** if extending the codebase: replace `'GOLD'` (Barrick Gold stock) with `'GC=F'` (gold futures), fix Cell 19's `start_date`/`end_date` parameter shadowing, pass `stock_list` (a list, not a scalar string) in batch loops, and import `KerasRegressor` from `scikeras.wrappers` to unlock the Cell 17 LSTM experiment.

---

## 6. Reproduction Guide

### Environment Setup

```bash
git clone https://github.com/GayenManish07/sensex-ml-forecast.git
cd sensex-ml-forecast
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install "numpy==1.23.5" "pandas==1.5.3" "scikit-learn==1.2.2" "matplotlib" \
            "yfinance==0.2.32" "requests==2.31.0" "beautifulsoup4==4.11.2" \
            "pandas-datareader" "html-table-parser-python3==0.3.1" "scikeras==0.12.0" "jupyter"
```

### Running Safely & Reproducing Results
1. Launch Jupyter (`jupyter notebook DSE315_Project_MG_21161_SP_21273.ipynb`) or upload the notebook to Google Colab.
2. **Expected Errors if Run Top-to-Bottom Verbatim:**
   - **Cell 17** will raise `ModuleNotFoundError: No module named 'keras.wrappers'` (legacy Keras wrapper import).
   - **Cell 20** (when called from Cells 21/24/27/30) may error on `plt.plot(yfinal.index, nse, ...)` if `nse` index length differs from `yfinal.index` (resolved in Cell 31/36 definitions).
   - **Cell 43** will iterate over characters of `'HDFCBANK.BO'` and raise `ValueError` on `'N'`.
3. **Minor Yahoo Finance Drift:** Because `yfinance` retroactively updates `Adj Close` after corporate actions (dividends/splits) and occasionally adjusts historical bars, live re-execution may show tiny floating-point shifts relative to the late-2023 Colab outputs recorded above.
