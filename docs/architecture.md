# Architecture & End-to-End Workflow

This document maps the system architecture, data pipelines, repository layout, and notebook execution topology of **`DSE315_Project_MG_21161_SP_21273.ipynb`**.

---

## 1. High-Level System Architecture

The notebook combines five distinct stages inside a single self-contained Google Colab workflow: **Universe Discovery**, **Exploratory Return Analysis**, **Deep Learning Sequence Prototyping (abandoned)**, **Classical ML Hyperparameter Search**, and **Chronological Out-of-Time Evaluation**.

```mermaid
flowchart TD
    subgraph S1["Stage 1: Environment & Universe Discovery (Cells 0-10)"]
        P1["Package Setup: yfinance, html-table-parser-python3"]
        P2["Wikipedia Scraper: List of BSE SENSEX companies"]
        P3["Persist & Load table1.csv (30 .BO Tickers)"]
        P1 --> P2 --> P3
    end

    subgraph S2["Stage 2: Exploratory Comparative Analysis (Cells 11-14, 41)"]
        E1["RELIANCE.BO vs ^NSEI Close Price (2022)"]
        E2["RELIANCE.BO vs ^NSEI Daily % Change (2022)"]
        E3["INFY.BO vs ^NSEI Cumulative % Return (2022)"]
    end

    subgraph S3["Stage 3: Sequence / LSTM Prototype (Cells 15-17)"]
        L1["AXISBANK.BO + 4 Macro Series (2019-2023)"]
        L2["5-Day Sliding Window: (908, 5, 10) / (227, 5, 10)"]
        L3["Keras LSTM + TimeSeriesSplit (Blocked: keras.wrappers ImportError)"]
        L1 --> L2 --> L3
    end

    subgraph S4["Stage 4: Classical ML GridSearchCV (Cells 18-19, 23, 26, 29, 35, 43)"]
        G1["Download Stock OHLCV + Macro Series"]
        G2["Align Dates via pd.concat + dropna()"]
        G3["80/20 Random Split (random_state=42)"]
        G4["3-Fold GridSearchCV (neg_mean_squared_error)"]
        G5["Ridge vs AdaBoost vs Random Forest: Best Hyperparams & Scatter Plots"]
        G1 --> G2 --> G3 --> G4 --> G5
    end

    subgraph S5["Stage 5: Chronological Forward Testing (Cells 20-21, 24, 27, 30-31, 36-40)"]
        T1["Train Window: 2017/2019-01-01 to 2023-09-30"]
        T2["Test Window: 2023-10-01 to 2023-10-31 or 2023-11-24"]
        T3["Instantiate Selected Ridge Model"]
        T4["Fit Full Train and Predict Forward Test & Train"]
        T5["MSE, R², Time-Series Forecast & % Change Plots"]
        T1 --> T3
        T2 --> T3
        T3 --> T4 --> T5
    end

    P3 --> S2
    P3 --> S3
    P3 --> S4
    G5 -->|"Manual Hyperparameter Copy"| T3
```

---

## 2. Data Ingestion & Alignment Flow

Every modeling experiment builds its tabular dataset on the fly from independent Yahoo Finance calls rather than a static CSV archive. Because Indian exchanges (BSE/NSE) and U.S. commodity/equity venues (NYSE/NYMEX) observe different market holiday calendars, aligning the streams requires an inner-join effect via `pd.concat(..., axis=1)` followed by `.dropna()`.

```mermaid
sequenceDiagram
    participant NB as Notebook Function
    participant WP as Wikipedia (BSE SENSEX)
    participant YF as Yahoo Finance API (yfinance)
    participant PD as pandas DataFrame
    participant SK as scikit-learn Estimator

    NB->>WP: GET /wiki/List_of_BSE_SENSEX_companies
    WP-->>NB: HTML Table 0 (30 constituents)
    NB->>PD: Save & reload table1.csv -> stock_list

    NB->>YF: Download stockname (1d OHLCV)
    NB->>YF: Download GOLD, CL=F, USDINR=X, (^NSEI optional)
    YF-->>NB: Individual daily DataFrames / Adj Close Series

    NB->>PD: next_close = data['Close'].shift(-1)
    NB->>PD: pd.concat([data, (nse), next_close, gold, fx, crude], axis=1)
    NB->>PD: dropna() for strict trading-day intersection
    PD-->>SK: X (7-10 numeric features), y (NEXT CLOSE)
    SK-->>NB: Fitted model, MSE, R², and matplotlib figures
```

### Temporal Framing Across Pipelines

The notebook actually contains **three distinct temporal framing patterns** across different cells:

| Pipeline Pattern | Notebook Cells | Target Variable | Feature Matrix (`X`) | Split Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **A. Shuffled GridSearch (Next-Day)** | 19, 23, 26, 29, 35 | `NEXT CLOSE` (`Close.shift(-1)`) | 10 features (with `NSE` in Cells 19/23/26/29) or 9 features (no `NSE` in Cell 35) | Random 80/20 `train_test_split` + 3-fold CV |
| **B. Chronological Forward Test (Next-Day)** | 20–21, 24, 27, 30–31, 36–38, 40 | `NEXT CLOSE` (`Close.shift(-1)`) | 7 features (`Open`, `Adj Close`, `Volume`, `GOLD`, `EXCHANGE_RATE`, `Crude Oil`, `Close`) or 8 features (`+ NSE` in Cell 37) | Strict temporal cut: train ends `2023-09-30`, test starts `2023-10-01` |
| **C. Sequence Tensor / Same-Day Variants** | 15 (LSTM prep); 39 & 43 (leaked same-day) | Cell 15: `NEXT CLOSE` (5-day window); Cells 39 & 43: same-day `Close` | Cell 15: `(N, 5, 10)` 3D tensor; Cell 43: 8 features (with 1-day shifted macro + same-day OHLC/`Adj Close`) | Cell 15: chronological 80/20; Cell 43: random 80/20 |

---

## 3. Repository Layout & Artifacts

```text
sensex-ml-forecast/
├── DSE315_Project_MG_21161_SP_21273.ipynb   # Original 44-cell Google Colab notebook (4.13 MB, 61 embedded plots)
├── README.md                                # Top-level showcase README with benchmarks & key plots
├── assets/                                  # 6 highest-signal PNG charts decoded read-only from notebook JSON
│   ├── reliance-vs-nifty-pct-change.png     # Cell 14: Daily % return comparison (RELIANCE.BO vs ^NSEI)
│   ├── infy-vs-nifty-cumulative-change.png  # Cell 41: Cumulative % return comparison (INFY.BO vs ^NSEI)
│   ├── hdfcbank-ridge-gridsearch-scatter.png # Cell 35: Actual vs Predicted scatter (HDFCBANK.BO Ridge)
│   ├── hdfcbank-train-fit.png               # Cell 36: 2017-2023 historical train fit (HDFCBANK.BO)
│   ├── hdfcbank-test-forecast.png           # Cell 36: Oct-Nov 2023 out-of-time forecast (HDFCBANK.BO)
│   └── tcs-test-forecast.png                # Cell 30: Oct 2023 out-of-time forecast (TCS.BO)
└── docs/                                    # Modular deep-recall documentation suite
    ├── architecture.md                      # This file: workflow, diagrams, function lineage
    ├── data-and-features.md                 # Tickers, macro indicators, correlations & split design
    ├── models-and-methodology.md            # Algorithms, hyperparameter grids, scaling & metrics
    ├── code-walkthrough.md                  # Complete 44-cell guide, dependencies & caveats register
    └── experiments-and-results.md           # Full benchmark tables, all 6 charts & reproduction steps
```

### Runtime-Generated Artifact (Not Committed)
- `table1.csv`: Created dynamically in Cell 9 when running the Wikipedia BSE SENSEX scraper (`datafr.to_csv('table1.csv', index=False)`) and immediately reloaded via `pd.read_csv("table1.csv")`.

---

## 4. Notebook Function Lineage & State Evolution

Because the notebook was authored iteratively in Google Colab without modularizing into `.py` files, two core functions — `gridsearch_on_train` and `test_data_real` — are **redefined multiple times** in-place across cells, mutating global namespace behavior as execution progresses top-to-bottom (and occasionally out of order during interactive sessions):

```mermaid
flowchart LR
    subgraph GS["gridsearch_on_train() Versions"]
        GS1["v1 (Cell 19): 10 features + global start_date/end_date NSE bug (238 rows)"]
        GS2["v2 (Cell 35): 9 features (no NSE), 336-combo Ridge grid (1,597 rows)"]
        GS3["v3 (Cell 43): Loop over stonks arg, lagged macro, same-day Close target (leakage + string bug)"]
        GS1 --> GS2 --> GS3
    end

    subgraph TDR["test_data_real() Versions"]
        TD1["v1 (Cell 20): Downloads NSE, uses 7 features (drops NSE), plots raw nse"]
        TD2["v2 (Cell 31): Removes NSE downloads, 7 features, fixes % plot"]
        TD3["v3 (Cell 36 & 40): No NSE, 7 features, prints merged_data (Cell 36 prints nextdayprice; Cell 40 omits it)"]
        TD4["v4 (Cell 37): Restores NSE into X (8 features), prints nextdayprice"]
        TD1 --> TD2 --> TD3 --> TD4
    end
```

### Key Architectural Observations
1. **Stateful Global Dependencies:** Functions inside Cells 19, 35, and 43 reference outer-scope variables (`start_date`, `end_date` set in Cells 13–14) rather than strictly encapsulating parameters.
2. **Interactive Colab History Preserved in Outputs:** Several saved cell outputs (notably Cells 19, 21, and 39) reflect slightly earlier versions of functions that were edited *after* execution without re-running the cell. Every discrepancy is tracked explicitly in [docs/code-walkthrough.md](code-walkthrough.md).
3. **No Persisted Model Checkpoints:** Models are trained in-memory inside each cell and discarded after printing metrics and rendering plots; hyperparameter transfer from `gridsearch_on_train` to `test_data_real` is performed manually by instantiating `Ridge(...)` in subsequent cells.
