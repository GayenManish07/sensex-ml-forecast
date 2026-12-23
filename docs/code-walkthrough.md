# Complete Code Walkthrough, Dependencies & Technical Caveats

This document provides a complete **cell-by-cell recall reference** covering all **44 cells** (`Cell 0` through `Cell 43`) of [`DSE315_Project_MG_21161_SP_21273.ipynb`](../DSE315_Project_MG_21161_SP_21273.ipynb), followed by the helper function inventory, exact environment dependencies, and an honest technical register of bugs, quirks, and caveats observed in the notebook.

---

## 1. Cell-by-Cell Notebook Walkthrough (Cells 0–43)

### Section A: Title, Package Installation & Imports (Cells 0–6)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **0** | Markdown | — | Project header: **DSE 315 (Data Science in Practice) Project** — *Stock Market Closing Price Prediction*, Team: *Modern Day Brokers*, Authors: *Manish Gayen 21161 & Srijan Pradhan 21273*. |
| **1** | Markdown | — | Section heading: *Installing Required Packages*. |
| **2** | Code | Executed | Installs `html-table-parser-python3==0.3.1` and verifies `yfinance==0.2.32` (and transitive dependencies on Google Colab Python 3.10). `#install twelvedata[matplotlib,plotly]` is commented out. |
| **3** | Markdown | — | Section heading: *Import Libraries*. |
| **4** | Code | Executed | Imports `numpy`, `pandas`, `train_test_split`, `LinearRegression`, `mean_squared_error`, `requests`, `BeautifulSoup`, `re`, `pandas_datareader` (`pdr`), `yfinance` (`yf`), `r2_score`, `matplotlib.pyplot`. |
| **5** | Code | Executed | Redundant imports of `yf`, `pd`, `train_test_split`, `LinearRegression`, `r2_score`, plus unused `ColumnTransformer` and `make_pipeline`. |
| **6** | Code | Executed | Imports modeling & tuning classes: `GridSearchCV`, `LinearRegression`, `Ridge`, `Lasso`, `RandomForestRegressor`, `SVR`, `AdaBoostRegressor`, `DecisionTreeRegressor`, unused `make_regression`, `mean_squared_error`, `r2_score`, `plt`. |

### Section B: Wikipedia Web Scraping of BSE SENSEX Constituents (Cells 7–10)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **7** | Markdown | — | Section heading: *Web Scrapping — Scrapping the Wikipedia Page of Sensex to get the Stocks Names*. |
| **8** | Code | Executed | Fetches `https://en.wikipedia.org/wiki/List_of_BSE_SENSEX_companies` via `requests.get`, parses with `BeautifulSoup(..., 'html.parser')`, prints all unique HTML tags and `<th>` header strings (`#`, `ticker Number`, `Symbol`, `Companies`, `Sector`, etc.). |
| **9** | Code | Executed | Extracts `soup.find_all('table')[0]` into a DataFrame (`30` rows × `5` cols), writes `table1.csv`, reloads it with `index='#'`, prints `table.head()` (`ASIANPAINT.BO` through `BAJAJFINSV.BO`) and `table.info()` (`30` non-null rows). |
| **10** | Code | Executed | Iterates over `table["Symbol"]`, prints and collects all **30 `.BO` tickers** into Python list `stock_list`. |

### Section C: Exploratory BSE vs. NIFTY 50 Comparison (Cells 11–14)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **11–12** | Markdown | — | Section headings: *Comparing Between Two Stocks — Reliance & NSE*. |
| **13** | Code | Executed | Defines `get_close_prices` & `plot_close_prices`; downloads `RELIANCE.BO` and `^NSEI` (`2022-01-01` to `2023-01-01`); plots raw close prices (`1000×600`). Sets global `start_date = '2022-01-01'` and `end_date = '2023-01-01'`. |
| **14** | Code | Executed | Defines `plot_percentage_change` (1-day `% change`); plots daily `%` volatility of `RELIANCE.BO` vs. `^NSEI` across 2022 (extracted to [`assets/reliance-vs-nifty-pct-change.png`](../assets/reliance-vs-nifty-pct-change.png)). |

### Section D: Abandoned LSTM Time-Series Prototype (Cells 15–17)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **15** | Code | Executed | Defines `load_data` for `AXISBANK.BO` (`2019-01-01` to `2023-10-31`) with `GOLD`, `CL=F`, `USDINR=X`, `^NSEI`, and `NEXT CLOSE`. Builds 5-timestep sliding-window tensors and splits chronologically 80/20: `X_train: (908, 5, 10)`, `X_test: (227, 5, 10)`, `y_train: (908,)`, `y_test: (227,)`. `StandardScaler` commented out. |
| **16** | Code | Executed | Installs `scikeras==0.12.0` (`scikit-learn==1.2.2`, `scipy==1.11.4`, `joblib==1.3.2`). |
| **17** | Code | **Error** | Attempts Keras LSTM (`create_lstm_model`) + `TimeSeriesSplit(n_splits=5)` + `GridSearchCV`, but crashes immediately at line 6: `from keras.wrappers import KerasRegressor` → `ModuleNotFoundError: No module named 'keras.wrappers'`. |

### Section E: Axis Bank (`AXISBANK.BO`) Tuning & Forward Evaluation (Cells 18–21)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **18** | Markdown | — | Section heading: **Axis Bank**. |
| **19** | Code | Executed | Defines `gridsearch_on_train` (v1: 10 features incl. `NSE`, 756-combo Ridge grid, 81-combo AdaBoost, 648-combo RF, 80/20 random split, `cv=3`). Calls it for `AXISBANK.BO` (`2019-01-01` to `2023-09-30`), but global `start_date`/`end_date` truncates `NSE` (and thus `merged_data`) to **238 rows (2022 only)**. Saved output includes `merged_data`, correlation matrix, `ConvergenceWarning` for `sag`, metrics (Ridge wins: `MSE 304.08`, `R² 0.9580`), and 3 Actual-vs-Predicted scatter plots. |
| **20** | Code | Executed (def) | Defines `test_data_real` (v1): downloads train & test periods (`GOLD`, `CL=F`, `USDINR=X`, `^NSEI`, stock), fits model on 7 features (`Open`, `Adj Close`, `Volume`, `GOLD`, `EXCHANGE_RATE`, `Crude Oil`, `Close`), evaluates test & train `MSE`/`R²`, and plots test forecast, train fit, and cumulative `%` change. |
| **21** | Code | Executed | Instantiates `Ridge(alpha=1e-6, fit_intercept=True, max_iter=200, solver='sag')` on `AXISBANK.BO` (`2019-01-01`–`2023-09-30` train [1,120 rows] → `2023-10-01`–`2023-10-31` test [18 rows]). Emits `ConvergenceWarning`; collapses to `test MSE = 74,753.19`, `test R² = -257.11`, `train R² = 0.0262`, `next day close price: 719.84`. |

### Section F: State Bank of India (`SBIN.BO`) (Cells 22–24)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **22** | Markdown | — | Section heading: **SBI**. |
| **23** | Code | Executed | Calls `gridsearch_on_train` (v1) for `SBIN.BO` (truncated to 238 rows in 2022). Prints data, correlation matrix, metrics (Ridge wins: `MSE 57.69`, `R² 0.9754`, `alpha=1.0`, `max_iter=200`, `solver='sag'`), and 3 scatter plots. |
| **24** | Code | Executed | Runs `test_data_real` on `SBIN.BO` (`2019–2023-09` train → Oct 2023 test [18 rows]) with `Ridge(alpha=1, max_iter=150, solver='sag')`. Emits `ConvergenceWarning`; collapses to `test MSE = 14,499.98`, `test R² = -73.20`, `train R² = 0.3460`. |

### Section G: Reliance Industries (`RELIANCE.BO`) (Cells 25–27)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **25** | Markdown | — | Section heading: **For Reliance**. |
| **26** | Code | Executed | Calls `gridsearch_on_train` (v1) for `RELIANCE.BO` (truncated to 238 rows in 2022). Ridge wins (`MSE 983.53`, `R² 0.9288`, `alpha=0.001`, `max_iter=100`, `solver='lsqr'`), followed by AdaBoost (`MSE 1,156.09`) and RF (`MSE 1,232.36`). |
| **27** | Code | Executed | Runs `test_data_real` on `RELIANCE.BO` (`2019–2023-09` train → Oct 2023 test [18 rows]) with `Ridge(alpha=0.001, max_iter=100, solver='sparse_cg')`. Converges cleanly: `train R² = 0.9942`, `test MSE = 605.08`, **`test R² = 0.5057`**. |

### Section H: Tata Consultancy Services (`TCS.BO`) & Axis Bank Re-Test (Cells 28–31)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **28** | Markdown | — | Section heading: *TCS Stocks*. |
| **29** | Code | Executed | Calls `gridsearch_on_train` (v1) for `TCS.BO` (truncated to 238 rows in 2022). Ridge wins (`MSE 1,410.79`, `R² 0.9808`, `alpha=0.1`, `max_iter=100`, `solver='lsqr'`). |
| **30** | Code | Executed | Runs `test_data_real` on `TCS.BO` (`2017–2023-09` train → Oct 2023 test [18 rows]) with `Ridge(alpha=0.1, max_iter=100, solver='lsqr')`. Achieves `train R² = 0.9977`, `test MSE = 3,034.35`, **`test R² = 0.6679`** (extracted to [`assets/tcs-test-forecast.png`](../assets/tcs-test-forecast.png)). |
| **31** | Code | Executed | Redefines `test_data_real` (v2: comments out `^NSEI` download and fixes `%` change plot) and re-runs `AXISBANK.BO` with `Ridge(alpha=1e-6, max_iter=200, solver='sag')` (`2019–2023-09` → Oct 2023). Still fails to converge (`test MSE = 74,753.19`, `test R² = -257.11`). |

### Section I: Infosys (`INFY.BO`, Unexecuted) & HDFC Bank (`HDFCBANK.BO`) + Axis Bank Fix (Cells 32–41)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **32** | Markdown | — | Section heading: **For INFOSYS**. |
| **33** | Code | **Not Executed** | Calls `gridsearch_on_train` for `INFY.BO` (`2017-01-01` to `2023-09-30`). Zero saved outputs. |
| **34** | Code | **Not Executed** | Calls `test_data_real` for `INFY.BO` with `Ridge(alpha=0.001, max_iter=100, solver='sparse_cg')`. Zero saved outputs. |
| **35** | Code | Executed | Defines unused helper `download_data_final` and redefines `gridsearch_on_train` (v2: drops `^NSEI`, 9 features, 336-combo Ridge grid). Runs on `HDFCBANK.BO` (`2017-01-03` to `2023-09-28`, **1,597 rows**). Ridge wins (`MSE 274.40`, `R² 0.9963`, `alpha=10.0`, `solver='auto'`); scatter plot extracted to [`assets/hdfcbank-ridge-gridsearch-scatter.png`](../assets/hdfcbank-ridge-gridsearch-scatter.png). |
| **36** | Code | Executed | Redefines `test_data_real` (v3: 7 features, no `NSE`, prints `nextdayprice`) and runs `HDFCBANK.BO` (`2017–2023-09` [1,597 rows] → `2023-10-01`–`2023-11-24` [35 rows]) with `Ridge(alpha=10.0, max_iter=100, solver='auto')`. **Best valid out-of-time result:** `test MSE = 137.01`, **`test R² = 0.7312`**, `train R² = 0.9957`, `nextdayprice = 1513.58` (plots extracted to [`assets/hdfcbank-test-forecast.png`](../assets/hdfcbank-test-forecast.png) and [`assets/hdfcbank-train-fit.png`](../assets/hdfcbank-train-fit.png)). |
| **37** | Code | Executed | Redefines `test_data_real` (v4: adds `NSE` into `X` → 8 features) and re-runs `HDFCBANK.BO` (`Ridge(alpha=10.0, solver='auto')`). Produces nearly identical metrics: `test MSE = 137.39`, **`test R² = 0.7305`**, `train R² = 0.9957`, `nextdayprice = 1514.78`. |
| **38** | Code | Executed | Assigns `RandomForestRegressor(...)` then immediately overwrites `model = Ridge(alpha=1e-6, fit_intercept=True, max_iter=100, solver='auto')`. Evaluates `AXISBANK.BO` (`2017–2023-09` [1,595 rows] → `2023-10-01`–`2023-11-24` [35 rows]). Converges cleanly: `train R² = 0.9928`, `test MSE = 219.84`, **`test R² = 0.4026`**. |
| **39** | Code | Executed (Leaked) | Identical source text to Cell 38, but saved output reflects an older/modified `test_data_real` without `NEXT CLOSE` (predicting same-day `Close` using same-day `Adj Close` + 1-day shifted macro): `test MSE = 0.0984`, `test R² = 0.999762`, `train R² = 0.999996` (**contemporaneous leakage**). |
| **40** | Code | **Not Executed** | Duplicate of Cell 36 `test_data_real` (without `nextdayprice` print) targeting `HDFCBANK.BO`. Zero saved outputs. |
| **41** | Code | Executed | Redefines `get_close_prices` & `plot_percentage_change` (now computing cumulative `%` change from Day 0) and plots `INFY.BO` vs. `^NSEI` across 2022 (extracted to [`assets/infy-vs-nifty-cumulative-change.png`](../assets/infy-vs-nifty-cumulative-change.png)). |

### Section J: Attempted Multi-Stock Batch GridSearch (Cells 42–43)

| Cell | Type | Status | Summary of Code & Saved Output |
| :-: | :--- | :--- | :--- |
| **42** | Markdown | — | Section heading: **Training Grid Search For All Listed Stocks**. |
| **43** | Code | **Partial + Error** | Redefines `download_data_final` (unused) and `gridsearch_on_train` (v3: iterates `for symbol in stonks:`, shifts macro by `+1` day, predicts same-day `y = merged_data['Close']` from same-day OHLC/`Adj Close`). Passes scalar string `stockname='HDFCBANK.BO'` instead of a list → iterates character-by-character over NYSE tickers **`'H'`, `'D'`, `'F'`, `'C'`, `'B'`, `'A'`** (1,693 rows each, leaked `R² = 0.996–0.99996`, 18 scatter plots), then fails on **`'N'`** (`Empty DataFrame` → `ValueError: With n_samples=0...`). |

---

## 2. Helper Function Inventory

| Function | Defined In Cell(s) | Role & Signatures |
| :--- | :--- | :--- |
| `get_close_prices(stock_symbol, start_date, end_date)` | 13, 14, 41 | Downloads daily `Close` series via `yf.download`. |
| `plot_close_prices(bse_data, nse_data, bse_symbol, nse_symbol)` | 13 | Plots raw closing prices of two series on a single Matplotlib axis. |
| `plot_percentage_change(bse_data, nse_data, bse_symbol, nse_symbol)` | 14 (1-day Δ), 41 (cum. Δ) | Plots day-over-day `%` change (Cell 14) or cumulative `%` return from day 0 (Cell 41). |
| `load_data(train_start_day, train_end_day, stockname)` | 15 | Downloads stock OHLCV + `GOLD`, `CL=F`, `USDINR=X`, `^NSEI` + `NEXT CLOSE`, returning `dropna()` DataFrame. |
| `create_lstm_model(optimizer, units, activation)` | 17 | Builds 1-layer Keras LSTM + Dense(1) regressor (unrun due to `keras.wrappers` error). |
| `gridsearch_on_train(...)` | 19 (v1), 35 (v2), 43 (v3) | End-to-end download, merge, correlation print, 80/20 split, 3-fold `GridSearchCV` over Ridge/AdaBoost/RF, metrics & scatter plots. |
| `test_data_real(...)` | 20 (v1), 31 (v2), 36 & 40 (v3), 37 (v4) | Downloads separate train & forward test windows, fits passed model, prints test/train MSE & R², plots test forecast, train fit, and test `%` change. |
| `download_data_final(start_day, end_day, stockname)` | 35, 43 | **Unused** helper with early `return` inside loop and global `start_date`/`end_date` shadowing. |

---

## 3. Library Dependencies & Original Runtime Environment

Observed from Google Colab stdout in Cells 2 and 16:

| Package | Saved Colab Version | Usage in Notebook |
| :--- | :---: | :--- |
| `python` | `3.10` | Google Colab kernel runtime |
| `yfinance` | `0.2.32` | Core historical OHLCV & macro data fetcher |
| `pandas` | `1.5.3` | DataFrames, date alignment, CSV I/O, shifting, correlation |
| `numpy` | `1.23.5` | Array & sequence tensor construction |
| `scikit-learn` | `1.2.2` | `Ridge`, `RandomForestRegressor`, `AdaBoostRegressor`, `DecisionTreeRegressor`, `GridSearchCV`, `train_test_split`, `TimeSeriesSplit`, `StandardScaler`, `mean_squared_error`, `r2_score` |
| `matplotlib` | Colab default | Line charts, scatter plots, percentage return visuals |
| `requests` | `2.31.0` | Fetching Wikipedia BSE SENSEX HTML page |
| `beautifulsoup4` | `4.11.2` | Parsing Wikipedia HTML table (`html.parser`) |
| `pandas-datareader` | Colab default | Imported in Cell 4 (`pdr`), unused |
| `html-table-parser-python3` | `0.3.1` | Installed in Cell 2 via `!pip install`, never imported |
| `scikeras` | `0.12.0` | Installed in Cell 16, never imported (Cell 17 mistakenly imported `keras.wrappers`) |
| `keras` / `tensorflow` | Colab default | Imported in Cell 17 (failed on removed `keras.wrappers`) |

---

## 4. Technical Caveats, Bugs & Gotchas

Documented transparently from read-only inspection of the original notebook (the `.ipynb` file itself is intentionally left unmodified):

1. **Global Variable Shadowing Truncates GridSearch to 2022 (Cells 19, 23, 26, 29):**
   Cell 19 downloads `^NSEI` with `start=start_date, end=end_date` (globals `'2022-01-01'` and `'2023-01-01'` from Cells 13–14) instead of `train_start_day` / `train_end_day`. Because `.dropna()` takes the date intersection, all four GridSearch runs (`AXISBANK.BO`, `SBIN.BO`, `RELIANCE.BO`, `TCS.BO`) were silently restricted to **238 rows from calendar year 2022**.
2. **Shuffled Split & Non-Temporal CV in `gridsearch_on_train` (Cells 19, 23, 26, 29, 35, 43):**
   `train_test_split(..., test_size=0.2, random_state=42)` shuffles rows randomly and `GridSearchCV(..., cv=3)` uses standard K-fold CV, allowing adjacent trading days to appear in both train and validation folds and inflating R² (`0.91–0.996`) compared to forward out-of-time testing (`0.40–0.73`).
3. **Unscaled Features Break `Ridge(solver='sag')` (Cells 19, 21, 24, 31):**
   Commenting out `StandardScaler` left raw `Volume` (`~10⁵–10⁶`) alongside `GOLD` (`~15`). On multi-year splits, `solver='sag'` failed to converge within `150–200` iterations, yielding `test R² = -257.11` (`AXISBANK.BO`) and `-73.20` (`SBIN.BO`). Switching to `solver='auto'` (Cell 38) fixed this immediately (`test R² = 0.4026`).
4. **Feature Mismatch Between Tuning and Testing:**
   GridSearch tuned on 10 features (Cells 19/23/26/29) or 9 features (Cell 35), whereas `test_data_real` dropped `High`, `Low`, and (except Cell 37) `NSE`, fitting only **7 features** (8 in Cell 37).
5. **Non-Linear Colab Execution History (Stale Outputs):**
   - Cell 19 prints `merged_data` and `corr_matrix` even though those `print()` statements are commented out in the saved code.
   - Cell 21 printed `merged_data`, `next day close price: 719.84`, and 4 downloads (no `NSE`), proving it executed against an earlier `test_data_real` definition before Cell 20 was edited.
   - Cell 39 has identical source code to Cell 38, yet its saved output (`9` columns, no `NEXT CLOSE`, `R² = 0.99976`) was generated by an earlier definition predicting **same-day `Close`** from same-day `Adj Close` (contemporaneous target leakage).
6. **Cell 43 Scalar-String Iteration Bug + Same-Day Target Leakage + Crash:**
   Passing `stockname = 'HDFCBANK.BO'` to `for symbol in stonks:` iterated over individual characters `'H'`, `'D'`, `'F'`, `'C'`, `'B'`, `'A'` (valid 1-letter NYSE tickers: Hyatt, Dominion Energy, Ford, Citigroup, Barnes Group, Agilent) while predicting same-day `Close` from same-day OHLC/`Adj Close` (`R² = 0.996–0.99996`), before crashing on `'N'` with `ValueError: With n_samples=0...`.
7. **`GOLD` Equity Proxy & Cross-Timezone Date Alignment:**
   Yahoo ticker `'GOLD'` fetches Barrick Gold Corp. stock (~$11–$18) rather than gold futures (`GC=F`), and U.S. closing prices (`GOLD`, `CL=F`) are merged onto the same calendar date as BSE closing prices (`15:30 IST`), which occur ~10 hours earlier.
8. **Near-Random-Walk 1-Day Lag in Forward Forecasts:**
   Converged forward test plots (`HDFCBANK.BO`, `TCS.BO`, `RELIANCE.BO`, `AXISBANK.BO`) exhibit a visible 1-day rightward lag behind actual price inflections because linear regression weights current-day `Close`/`Adj Close` heavily ($\hat{C}_{t+1} \approx C_t + \epsilon$).
9. **Incomplete / Overwritten Experiments:**
   - Cell 17 LSTM failed with `ModuleNotFoundError: No module named 'keras.wrappers'` despite installing `scikeras` in Cell 16.
   - Cells 33–34 (`INFY.BO`) and Cell 40 (`HDFCBANK.BO` duplicate) were never executed (no saved outputs).
   - Cells 38–39 instantiate `model = RandomForestRegressor(...)` and immediately overwrite `model = Ridge(...)` on the next line.
   - Hyperparameter transfer was occasionally manual/altered (Cell 23 found `max_iter=200` vs. Cell 24 `max_iter=150`; Cell 26 found `solver='lsqr'` vs. Cell 27 `solver='sparse_cg'`).
10. **Deprecated `scikit-learn` Parameter & Unused Helper:**
    - `RandomForestRegressor(max_features='auto')` emits a `FutureWarning` in `scikit-learn 1.2.2` and breaks in `scikit-learn >= 1.3`.
    - `test_data_real` Cell 20 contains `plt.plot(yfinal.index, nse, ...)` (which mismatches lengths/scales if run verbatim).
    - `download_data_final` (Cells 35 & 43) is never called and returns on the first iteration of its loop.
