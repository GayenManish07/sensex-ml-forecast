# Architecture & End-to-End Workflow

This document maps the system architecture, data pipelines, repository layout, and notebook execution topology of **`DSE315_Project_MG_21161_SP_21273.ipynb`**.

---

## 1. High-Level System Architecture

The notebook combines five distinct stages inside a single self-contained Google Colab workflow: **Universe Discovery**, **Exploratory Return Analysis**, **Deep Learning Sequence Prototyping (abandoned)**, **Classical ML Hyperparameter Search**, and **Chronological Out-of-Time Evaluation**.

![End-to-End Classical ML Pipeline Architecture](../assets/pipeline-architecture.png)

---

## 2. Data Ingestion & Alignment Flow

Every modeling experiment builds its tabular dataset on the fly from independent Yahoo Finance calls rather than a static CSV archive. Because Indian exchanges (BSE/NSE) and U.S. commodity/equity venues (NYSE/NYMEX) observe different market holiday calendars, aligning the streams requires an inner-join effect via `pd.concat(..., axis=1)` followed by `.dropna()`.

![Data Ingestion, Calendar Alignment and Regression Framing](../assets/data-alignment-flow.png)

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
├── assets/                                  # Custom architecture diagrams + 6 decoded notebook charts
│   ├── pipeline-architecture.png            # End-to-end classical ML pipeline diagram
│   ├── data-alignment-flow.png              # Runtime data ingestion & calendar alignment sequence
│   ├── notebook-lineage.png                 # Function lineage across gridsearch_on_train & test_data_real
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

![Notebook Function Lineage and State Evolution](../assets/notebook-lineage.png)

### Key Architectural Observations
1. **Stateful Global Dependencies:** Functions inside Cells 19, 35, and 43 reference outer-scope variables (`start_date`, `end_date` set in Cells 13–14) rather than strictly encapsulating parameters.
2. **Interactive Colab History Preserved in Outputs:** Several saved cell outputs (notably Cells 19, 21, and 39) reflect slightly earlier versions of functions that were edited *after* execution without re-running the cell. Every discrepancy is tracked explicitly in [docs/code-walkthrough.md](code-walkthrough.md).
3. **No Persisted Model Checkpoints:** Models are trained in-memory inside each cell and discarded after printing metrics and rendering plots; hyperparameter transfer from `gridsearch_on_train` to `test_data_real` is performed manually by instantiating `Ridge(...)` in subsequent cells.
