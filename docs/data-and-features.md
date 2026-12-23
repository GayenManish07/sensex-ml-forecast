# Data Sources, Feature Engineering & Splitting Strategy

This document catalogs every dataset, ticker, macro indicator, correlation finding, engineered feature, and train/test split strategy present in `DSE315_Project_MG_21161_SP_21273.ipynb`.

---

## 1. BSE SENSEX Universe (Web Scraping — Cells 8–10)

The project starts by programmatically discovering India's flagship 30-stock **BSE SENSEX** index constituents from Wikipedia:

- **Source URL:** `https://en.wikipedia.org/wiki/List_of_BSE_SENSEX_companies`
- **Scraper Stack:** `requests.get(url)` + `BeautifulSoup(x.text, 'html.parser')`
- **Extracted Schema (`table1.csv`, 30 rows × 4 non-index columns):**
  - `#` (`int64`, index `1..30`), `ticker Number` (`int64`), `Symbol` (`object`), `Companies` (`object`), `Sector` (`object`).
  - Example rows verified from Cell 9 output:
    - `1` | `500820` | `ASIANPAINT.BO` | Asian Paints | Paints
    - `2` | `532215` | `AXISBANK.BO` | Axis Bank | Banking - Private
    - `3` | `532977` | `BAJAJ-AUTO.BO` | Bajaj Auto | Automobile
    - `4` | `500034` | `BAJFINANCE.BO` | Bajaj Finance | Finance (NBFC)
    - `5` | `532978` | `BAJAJFINSV.BO` | Bajaj Finserv | Finance (Investment)

### Complete Scraped 30-Stock Universe (`stock_list`, Cell 10)

| # | Ticker | # | Ticker | # | Ticker |
| :-: | :--- | :-: | :--- | :-: | :--- |
| 1 | `ASIANPAINT.BO` | 11 | `HINDUNILVR.BO` | 21 | `NTPC.BO` |
| 2 | `AXISBANK.BO` *(modeled)* | 12 | `ICICIBANK.BO` | 22 | `ONGC.BO` |
| 3 | `BAJAJ-AUTO.BO` | 13 | `INDUSINDBK.BO` | 23 | `POWERGRID.BO` |
| 4 | `BAJFINANCE.BO` | 14 | `INFY.BO` *(EDA; ML unrun)* | 24 | `RELIANCE.BO` *(EDA + modeled)* |
| 5 | `BAJAJFINSV.BO` | 15 | `ITC.BO` | 25 | `SBIN.BO` *(modeled)* |
| 6 | `BHARTIARTL.BO` | 16 | `KOTAKBANK.BO` | 26 | `SUNPHARMA.BO` |
| 7 | `DRREDDY.BO` | 17 | `LT.BO` | 27 | `TCS.BO` *(modeled)* |
| 8 | `HCLTECH.BO` | 18 | `M&M.BO` | 28 | `TECHM.BO` |
| 9 | `JSWSTEEL.BO` | 19 | `MARUTI.BO` | 29 | `TITAN.BO` |
| 10 | `HDFCBANK.BO` *(modeled)* | 20 | `NESTLEIND.BO` | 30 | `ULTRACEMCO.BO` |

---

## 2. Market & Macroeconomic Data (`yfinance`, Daily `1d`)

All numerical time series are fetched using `yfinance.download(..., interval='1d')` (`yfinance==0.2.32`).

### Target Equities & External Exogenous Series

| Column Name in DataFrame | Yahoo Finance Ticker | Asset / Market Represented | Field Used | Typical Range Observed in Outputs |
| :--- | :--- | :--- | :--- | :--- |
| `Open`, `High`, `Low`, `Close`, `Adj Close`, `Volume` | `<SYMBOL>.BO` | Target BSE-listed equity (INR; BSE trading hours 09:15–15:30 IST) | All 6 OHLCV columns | `SBIN` ~460–620; `AXISBANK` ~444–1,045; `HDFCBANK` ~590–1,680; `RELIANCE` ~2,221–2,590; `TCS` ~3,219–3,888 INR |
| `GOLD` | `GOLD` | **Barrick Gold Corporation** (NYSE equity proxy — *not* COMEX gold futures `GC=F`) | `Adj Close` | ~11.01 – 17.73 USD |
| `Crude Oil` | `CL=F` | WTI Crude Oil front-month futures (NYMEX) | `Adj Close` | ~46.54 – 93.68 USD/bbl |
| `EXCHANGE_RATE` | `USDINR=X` | US Dollar / Indian Rupee spot exchange rate | `Adj Close` | ~67.73 – 85.19 INR/USD |
| `NSE` | `^NSEI` | NIFTY 50 Index (National Stock Exchange of India) | `Adj Close` | ~8,190.50 – 19,811.85 pts |

> **Domain Nuance — `GOLD` Ticker & Timezone Alignment:**
> 1. Passing `'GOLD'` to Yahoo Finance downloads **Barrick Gold Corp.** (a gold-mining stock trading around `$11–$18`), rather than gold bullion futures (`GC=F`, ~$1,200–$2,000/oz). While Barrick Gold correlates with gold prices, it carries equity-specific variance.
> 2. Merging BSE `.BO` daily bars (closing 15:30 IST) with NYSE/NYMEX daily closes (`GOLD`, `CL=F`, closing 16:00 EST / 02:30 IST next morning) on the same calendar date means day-$t$ rows combine Indian close prices with U.S. close prices finalized ~10 hours later — valid for predicting day $t+1$ BSE close *prior to India's next market open*, but unavailable right at day-$t$ BSE market close.

---

## 3. Exact Date Ranges, Row Counts & Missing-Value Handling

### Missing-Value Strategy
Across all modeling cells, series are concatenated along the DatetimeIndex (`pd.concat([...], axis=1)`) and filtered with `.dropna()`. No imputation (forward-fill or interpolation) is applied. Consequently:
- Any calendar date where **either** Indian markets (BSE/NSE) **or** U.S. markets (`GOLD`, `CL=F`) are closed for a regional holiday is dropped.
- The **final trading day** of every downloaded slice is also dropped because `NEXT CLOSE = data['Close'].shift(-1)` produces `NaN` on the last row.

### Verified Dataset Dimensions Across Every Executed Cell

| Experiment / Cells | Stock(s) | Requested Dates | Actual Aligned Date Span | Aligned Rows | Columns (`X` Features) | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- |
| **EDA (Cells 13–14)** | `RELIANCE.BO`, `^NSEI` | `2022-01-01` → `2023-01-01` | Jan 2022 – Dec 2022 | ~248 trading days | Close / Daily % Δ | Visual comparison only |
| **EDA (Cell 41)** | `INFY.BO`, `^NSEI` | `2022-01-01` → `2023-01-01` | Jan 2022 – Dec 2022 | ~248 trading days | Cumulative % Δ | Base-indexed to first trading day |
| **LSTM Prep (Cell 15)** | `AXISBANK.BO` | `2019-01-01` → `2023-10-31` | 2019–2023 (1,139 rows → 1,135 seqs) | 908 train / 227 test seqs | 10 features × 5 timesteps | Chronological 80/20 sequence split |
| **GridSearch (Cells 19, 23, 26, 29)** | `AXISBANK.BO`, `SBIN.BO`, `RELIANCE.BO`, `TCS.BO` | `2017/2019-01-01` → `2023-09-30` | **`2022-01-03` → `2022-12-30`** | **238** (190 train / 48 test) | 11 cols (**10** features) | Silently truncated to 2022 due to `start_date`/`end_date` shadowing on `^NSEI` |
| **GridSearch (Cell 35)** | `HDFCBANK.BO` | `2017-01-01` → `2023-09-30` | `2017-01-03` → `2023-09-28` | **1,597** (1,277 train / 320 test) | 10 cols (**9** features) | `NSE` omitted → full 6.75-year span preserved |
| **Forward Test (Cells 21, 31)** | `AXISBANK.BO` | Train `2019-01`–`2023-09`; Test Oct 2023 | Train `2019-01-02`–`2023-09-28`; Test Oct 2023 | **1,120** train / **18** test | 10 cols (**7** features) | `High`, `Low`, `NSE` omitted from `X` |
| **Forward Test (Cells 24, 27, 30)** | `SBIN.BO`, `RELIANCE.BO`, `TCS.BO` | Train `2017/2019-01`–`2023-09`; Test Oct 2023 | Train through `2023-09-28`; Test Oct 2023 | ~1,120–1,597 train / **18** test | 11 cols (**7** features) | `NSE` downloaded & described, but excluded from `X` |
| **Forward Test (Cell 36)** | `HDFCBANK.BO` | Train `2017-01`–`2023-09`; Test `2023-10-01`–`11-24` | Train `2017-01-03`–`2023-09-28`; Test Oct–Nov 2023 | **1,597** train / **35** test | 10 cols (**7** features) | No `NSE` |
| **Forward Test (Cell 37)** | `HDFCBANK.BO` | Train `2017-01`–`2023-09`; Test `2023-10-01`–`11-24` | Train `2017-01-03`–`2023-09-28`; Test Oct–Nov 2023 | **1,597** train / **35** test | 11 cols (**8** features) | Adds `NSE` into `X` (ablation vs Cell 36) |
| **Forward Test (Cell 38)** | `AXISBANK.BO` | Train `2017-01`–`2023-09`; Test `2023-10-01`–`11-24` | Train `2017-01-03`–`2023-09-28`; Test Oct–Nov 2023 | **1,595** train / **35** test | 10 cols (**7** features) | Converged `Ridge(solver='auto')` |
| **Leaked Test (Cell 39)** | `AXISBANK.BO` | Train `2017-01`–`2023-09`; Test `2023-10-01`–`11-24` | Train `2017-01-04`–`2023-09-29`; Test Oct–Nov 2023 | **1,595** train / **35** test | 9 cols (no `NEXT CLOSE`) | Stale function predicted same-day `Close` with 1-day lagged macro |
| **Buggy Loop (Cell 43)** | `'H','D','F','C','B','A'` (crash `'N'`) | `2017-01-01` → `2023-09-30` | `2017-01-04` → `2023-09-29` | **1,693** each (`'N'` = 0) | 9 cols (**8** features) | Scalar string `'HDFCBANK.BO'` iterated char-by-char; same-day `Close` target |

---

## 4. Feature Engineering & Target Formulation

Unlike technical-indicator-heavy trading pipelines (e.g., RSI, MACD, Bollinger Bands), this notebook deliberately relies on **raw OHLCV levels + exogenous macro asset levels** rather than derived technical oscillators. The exact transformations implemented are:

1. **Next-Day Target Construction (`NEXT CLOSE`):**
   $$\text{NEXT CLOSE}_t = \text{Close}_{t+1} \quad \text{via } \texttt{data['Close'].shift(-1)}$$
2. **Daily Percentage Return (EDA — Cell 14):**
   $$r_t = \frac{\text{Close}_t - \text{Close}_{t-1}}{\text{Close}_{t-1}} \times 100$$
3. **Cumulative Percentage Change from First Day (EDA — Cell 41 & `test_data_real` diagnostic plot):**
   $$R_t = \frac{\text{Close}_t - \text{Close}_0}{\text{Close}_0} \times 100$$
4. **5-Day Sliding Window Sequence Tensor (LSTM Prototype — Cell 15):**
   Stacks 5 consecutive daily 10-feature rows `[t, t+1, t+2, t+3, t+4]` to predict `NEXT CLOSE` at `t+4`, reshaping `(1139, 10)` into `X_sequences` of shape `(1135, 5, 10)`.
5. **1-Day Lagged Macro Features (Cell 43 & Cell 39 runtime output only):**
   `gold`, `crude`, and `exchange_rate` shifted by `+1` day via `.shift(1)` — though in those cells the target was same-day `Close`, which leaked directly via same-day `Open`, `High`, `Low`, and `Adj Close`.

### Feature Subset Differences Between Tuning and Testing

| Feature | GridSearch v1 (Cells 19, 23, 26, 29) | GridSearch v2 (Cell 35) | `test_data_real` (Cells 21, 24, 27, 30, 31, 36, 38) | `test_data_real` +NSE (Cell 37) |
| :--- | :---: | :---: | :---: | :---: |
| `Open` | Yes | Yes | Yes | Yes |
| `High` | Yes | Yes | **Dropped** | **Dropped** |
| `Low` | Yes | Yes | **Dropped** | **Dropped** |
| `Close` | Yes | Yes | Yes | Yes |
| `Adj Close` | Yes | Yes | Yes | Yes |
| `Volume` | Yes | Yes | Yes | Yes |
| `GOLD` | Yes | Yes | Yes | Yes |
| `EXCHANGE_RATE` | Yes | Yes | Yes | Yes |
| `Crude Oil` | Yes | Yes | Yes | Yes |
| `NSE` (`^NSEI`) | Yes | **Dropped** | **Dropped** | Yes |
| **Total Features** | **10** | **9** | **7** | **8** |

---

## 5. Exploratory Correlation Analysis

From the saved Pearson correlation matrices printed in Cells 19, 23, 26, 29, and 35, the correlation of every predictor against the target **`NEXT CLOSE`** reveals strong regime and sector effects:

| Predictor | `AXISBANK.BO` (2022, n=238) | `SBIN.BO` (2022, n=238) | `RELIANCE.BO` (2022, n=238) | `TCS.BO` (2022, n=238) | `HDFCBANK.BO` (2017–2023, n=1,597) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Close`** | `+0.9866` | `+0.9859` | `+0.9375` | `+0.9803` | **`+0.9978`** |
| **`Adj Close`** | `+0.9867` | `+0.9859` | `+0.9369` | `+0.9803` | `+0.9977` |
| **`High`** | `+0.9817` | `+0.9817` | `+0.9183` | `+0.9757` | `+0.9970` |
| **`Low`** | `+0.9818` | `+0.9810` | `+0.9157` | `+0.9723` | `+0.9970` |
| **`Open`** | `+0.9748` | `+0.9745` | `+0.8778` | `+0.9656` | `+0.9960` |
| **`NSE` (`^NSEI`)** | `+0.8483` | `+0.8533` | `+0.2836` | `+0.1578` | *N/A (omitted)* |
| **`EXCHANGE_RATE`** | `+0.5339` | `+0.6489` | `+0.1657` | **`-0.7991`** | `+0.7859` |
| **`Crude Oil`** | `-0.7405` | **`-0.8084`** | `+0.1279` | `+0.0917` | `+0.5839` |
| **`GOLD`** | `-0.3146` | `-0.5513` | `+0.0901` | `+0.6513` | `+0.3352` |
| **`Volume`** | `+0.0562` | `-0.2136` | `-0.1190` | `-0.0835` | `-0.0702` |

### Analytical Insights from the Correlation Matrices
1. **Extreme Multicollinearity & Autocorrelation:** `Open`, `High`, `Low`, `Close`, and `Adj Close` correlate at `0.949–0.99998` with one another and `0.878–0.998` with `NEXT CLOSE`. This directly explains why L2-regularized **Ridge Regression** excels while unregularized OLS would suffer severe variance inflation.
2. **Sector-Specific Macro Sensitivity (2022 Regime):**
   - **Banking (`AXISBANK.BO`, `SBIN.BO`):** Closely tracked the broad market (`NSE r = +0.85`) and showed strong negative correlation with crude oil spikes (`r = -0.74` to `-0.81`, reflecting India's oil-import inflation pressure on domestic financials).
   - **Energy/Conglomerate (`RELIANCE.BO`):** Showed weak positive correlation with crude oil (`+0.13`) and lowest `Close → NEXT CLOSE` autocorrelation (`0.9375`), corresponding to higher idiosyncratic volatility and lower GridSearch R² (`0.9288`).
   - **IT Services (`TCS.BO`):** Strongly negatively correlated with `USDINR=X` (`-0.799`) during 2022 as global tech sell-offs coincided with USD strengthening against the INR, and weakly linked to `^NSEI` (`+0.158`).
   - **Multi-Year Secular Drift (`HDFCBANK.BO`, 2017–2023):** Over 6.75 years, secular upward trends in both HDFC Bank's price (`~595 → 1,530 INR`) and USD/INR (`~68 → 83`) inflate spurious trend correlations (`EXCHANGE_RATE r = +0.786`, `Crude Oil r = +0.584`).
3. **Near-Zero Linear Signal in `Volume`:** Volume correlates weakly (`|r| ≤ 0.21`) with price levels across every stock, yet its raw magnitude (`10⁵–10⁶`) dominates unscaled gradient steps in `Ridge(solver='sag')`.

---

## 6. Train / Test Splitting Strategies

The notebook employs **three splitting schemes** with markedly different leakage characteristics:

1. **Random 80/20 Holdout + Standard 3-Fold CV (`gridsearch_on_train`, Cells 19, 23, 26, 29, 35, 43):**
   - Uses `train_test_split(X, y, test_size=0.2, random_state=42)` (default `shuffle=True`) and `GridSearchCV(..., cv=3)`.
   - **Caveat:** Shuffling daily stock prices puts day $t-1$ and day $t+1$ in the training fold while testing on day $t$, turning forecasting into interpolation and inflating R² to `0.91–0.996`.
2. **Strict Chronological Out-of-Time Split (`test_data_real`, Cells 20–21, 24, 27, 30–31, 36–38):**
   - Trains on multi-year historical data (`2017-01-01` or `2019-01-01` through `2023-09-30`) and evaluates exclusively on unseen future trading days (`2023-10-01` to `2023-10-31` [18 rows] or `2023-10-01` to `2023-11-24` [35 rows]).
   - **Strength:** Accurately reflects real-world forward deployment, yielding realistic `R²` between `0.4026` and `0.7312` for converged models.
3. **Chronological Sequence Split + `TimeSeriesSplit` (LSTM Prototype, Cells 15 & 17):**
   - Splits 5-day sequences at `split_index = int(0.8 * len(X_sequences))` (`908` train / `227` test) and configures `TimeSeriesSplit(n_splits=5)` for CV (conceptually soundest split in the notebook, though Cell 17 failed on the deprecated `keras.wrappers` import).
