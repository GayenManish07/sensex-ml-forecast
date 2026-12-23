# Models, Hyperparameter Tuning & Methodology

This document explains the mathematical formulation, `scikit-learn` configuration, hyperparameter search grids, scaling trade-offs, and evaluation metrics used across all classical ML and prototype models in `DSE315_Project_MG_21161_SP_21273.ipynb`.

---

## 1. Supervised Regression Formulation

Given daily market and macroeconomic feature vector $\mathbf{x}_t \in \mathbb{R}^d$ observed on trading day $t$, the core modeling objective is one-step-ahead closing price regression:

$$\hat{y}_t = \hat{C}_{t+1} = f_{\theta}(\mathbf{x}_t)$$

where $y_t = \text{Close}_{t+1}$ (`NEXT CLOSE = data['Close'].shift(-1)`), and $d \in \{7, 8, 9, 10\}$ depending on whether `High`, `Low`, and `NSE` are included in `X`.

---

## 2. Classical ML Algorithms Evaluated

Although `LinearRegression`, `Lasso`, and `SVR` are imported in Cell 6 and sketched as commented-out entries inside `models` and `param_grids`, **three classical regression families** are actually trained and benchmarked across all stocks:

### 2.1 Ridge Regression (`sklearn.linear_model.Ridge`)

Ridge Regression minimizes the $L_2$-penalized residual sum of squares:

$$\min_{\mathbf{w}, b} \sum_{i=1}^{n} \left(y_i - \mathbf{w}^\top \mathbf{x}_i - b\right)^2 + \alpha \|\mathbf{w}\|_2^2$$

- **Why It Dominated This Task:**
  1. **Collinearity Stabilization:** OHLC (`Open`, `High`, `Low`, `Close`, `Adj Close`) features exhibit pairwise Pearson correlations between `0.949` and `0.99998`. Adding $\alpha \mathbf{I}$ to $\mathbf{X}^\top \mathbf{X}$ conditions the normal equations and stabilizes coefficient weights.
  2. **Extrapolation Capability:** Unlike decision-tree ensembles (which cannot predict values outside the min/max range of training leaf targets), linear models extrapolate seamlessly when stocks reach new all-time highs during out-of-time testing (e.g., `AXISBANK.BO` exceeding 1,040 INR in Oct–Nov 2023).
- **Solver Sensitivity (Critical Finding):**
  The notebook searches across 7 Ridge solvers: `'auto'`, `'svd'`, `'cholesky'`, `'lsqr'`, `'sparse_cg'`, `'sag'`, and `'saga'`:
  - **Closed-form / Krylov solvers (`auto`, `svd`, `cholesky`, `lsqr`, `sparse_cg`)** solve the linear system reliably even with unscaled features (`Volume` $\sim 10^6$ vs. `GOLD` $\sim 15$).
  - **Stochastic Average Gradient (`sag`)** relies on step-size bounds inversely proportional to the largest feature squared norm ($\max_i \|\mathbf{x}_i\|_2^2$). Without `StandardScaler`, raw `Volume` shrinks the effective step size so severely that `max_iter=150` or `200` terminates far from the optimum (`ConvergenceWarning`), collapsing predictions on `AXISBANK.BO` (`R² = -257.11`) and `SBIN.BO` (`R² = -73.20`).

### 2.2 Random Forest Regressor (`sklearn.ensemble.RandomForestRegressor`)

Random Forest builds an ensemble of $M$ decorrelated CART regression trees trained on bootstrap samples (or full samples when `bootstrap=False`) with random feature subsampling at each split:

$$\hat{y}(\mathbf{x}) = \frac{1}{M} \sum_{m=1}^{M} T_m(\mathbf{x})$$

- **Strengths & Limitations Observed:**
  - Consistently ranked **#2** on 4 of 5 stocks in GridSearchCV (`HDFCBANK.BO`, `TCS.BO`, `SBIN.BO`, `AXISBANK.BO`) and `#3` on `RELIANCE.BO`.
  - Feature subsampling (`max_features='sqrt'` or `'log2'`) reduced variance compared to `'auto'` (all features) on all 5 BSE SENSEX runs.
  - Because `RandomForestRegressor` averages piecewise-constant leaf means, its errors increase slightly near extreme price values compared to Ridge (`MSE 320.25` vs. `274.40` on `HDFCBANK.BO`).
  - **API Deprecation Note:** The grid includes `'max_features': 'auto'`, which triggers a `FutureWarning` in `scikit-learn 1.2.2` and raises an `InvalidParameterError` in `scikit-learn >= 1.3`.

### 2.3 AdaBoost Regressor (`sklearn.ensemble.AdaBoostRegressor`)

Implements the **AdaBoost.R2** boosting algorithm, sequentially fitting weak regression trees (`DecisionTreeRegressor`) while reweighting training samples proportional to their normalized prediction residuals:

- Loss weighting functions searched: `'linear'` ($L_i = e_i / D$), `'square'` ($L_i = (e_i / D)^2$), and `'exponential'` ($L_i = 1 - \exp(-e_i / D)$).
- Base estimators searched: `DecisionTreeRegressor(max_depth=3)`, `DecisionTreeRegressor(max_depth=5)`, and `None` (which defaults in `scikit-learn` to `DecisionTreeRegressor(max_depth=3)`).
- **Performance Observed:** Ranked **#3** on 4 of 5 BSE SENSEX stocks (and narrowly `#2` ahead of Random Forest on `RELIANCE.BO`, `MSE 1,156.09` vs. `1,232.36`). Deeper base trees (`max_depth=5`) were selected on `AXISBANK.BO`, `SBIN.BO`, and `HDFCBANK.BO`, whereas `max_depth=3` won on `RELIANCE.BO` and `TCS.BO`.

---

## 3. Commented-Out Baselines & Unexecuted LSTM Prototype

| Model | Location in Notebook | Status | Configured Parameters / Blocking Reason |
| :--- | :--- | :--- | :--- |
| **`LinearRegression`** | Cells 4, 5, 6, 19, 35, 43 | Imported, commented out | Unregularized OLS baseline commented out in `models` dict |
| **`Lasso`** | Cells 6, 19, 35, 43 | Imported, commented out | Commented grid: `{'alpha': [0.1, 1.0, 10.0]}` |
| **`SVR`** | Cells 6, 19, 35, 43 | Imported, commented out | Commented grid: `{'C': [0.1, 1.0, 10.0], 'kernel': ['linear', 'poly', 'rbf', 'sigmoid']}` |
| **Keras `LSTM`** | Cells 15–17 | **Failed on import** | `Sequential([LSTM(units, activation, input_shape=(5,10)), Dense(1)])`, `loss='mean_squared_error'`, `epochs=10`, `batch_size=32`, `StandardScaler`, `TimeSeriesSplit(n_splits=5)`, grid `optimizer=['adam','rmsprop']`, `units=[50,100]`, `activation=['relu','tanh']`. Blocked by `ModuleNotFoundError: No module named 'keras.wrappers'` (should have imported `KerasRegressor` from `scikeras.wrappers` installed in Cell 16). |

---

## 4. Hyperparameter Search Spaces (`GridSearchCV`)

All classical hyperparameter tuning uses:
- `GridSearchCV(estimator=model, param_grid=param_grid, scoring='neg_mean_squared_error', cv=3, n_jobs=-1)`

| Model | Hyperparameter | Grid v1 (Cells 19, 23, 26, 29) | Grid v2 (Cells 35, 43) | Candidate Combos (×3 CV Fits) |
| :--- | :--- | :--- | :--- | :---: |
| **Ridge** | `alpha` | `[1e-6, 1e-5, 1e-3, 0.1, 1.0, 10.0]` (6) | `[1e-6, 1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0]` (8) | v1: **756** (2,268 fits); v2: **336** (1,008 fits) |
| | `fit_intercept` | `[True, False]` (2) | `[True, False]` (2) | |
| | `solver` | `['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga']` (7) | Same (7) | |
| | `max_iter` | `[100, 150, 200, 250, 300, 350, 400, 450, 500]` (9) | `[100, 500, 1000]` (3) | |
| **AdaBoost** | `random_state` | `[7]` (1) | Same (1) | **81** (243 fits) |
| | `n_estimators` | `[50, 100, 200]` (3) | Same (3) | |
| | `learning_rate` | `[0.01, 0.1, 1.0]` (3) | Same (3) | |
| | `loss` | `['linear', 'square', 'exponential']` (3) | Same (3) | |
| | `estimator` | `[DT(max_depth=3), DT(max_depth=5), None]` (3) | Same (3) | |
| **Random Forest** | `n_estimators` | `[50, 100, 200]` (3) | Same (3) | **648** (1,944 fits) |
| | `max_depth` | `[None, 10, 20, 30]` (4) | Same (4) | |
| | `min_samples_split` | `[2, 5, 10]` (3) | Same (3) | |
| | `min_samples_leaf` | `[1, 2, 4]` (3) | Same (3) | |
| | `max_features` | `['auto', 'sqrt', 'log2']` (3) | Same (3) | |
| | `bootstrap` | `[True, False]` (2) | Same (2) | |

---

## 5. Preprocessing & Scaling Decision

In Cells 15 and 19, `StandardScaler` is imported and explicitly commented out with the inline note:

```python
#scaler = StandardScaler()
#X_train = scaler.fit_transform(X_train)
#X_test = scaler.transform(X_test)
#standard scaler was removed due to poor performance
```

### Technical Assessment of Omitting Scaling
- **Tree Ensembles (`RandomForestRegressor`, `AdaBoostRegressor`):** Invariant to monotonic feature scaling — removing `StandardScaler` has zero effect on splits.
- **Ridge Regression (`Ridge`):** Strongly *not* scale-invariant because the penalty $\alpha \|\mathbf{w}\|_2^2$ penalizes raw-unit weights unequally across features (`Volume` $\sim 10^5–10^6$ requires tiny weights $w_{\text{vol}} \sim 10^{-6}$ while `GOLD` $\sim 15$ can take large weights). Worse, iterative first-order solvers (`sag`, `saga`) require standardized inputs to converge reliably.
- **Why `sag` Still Won GridSearch in Cells 19 & 23, Then Failed in Cells 21 & 24:** On the tiny 238-row, single-year 2022 split in Cells 19 and 23, the price distribution was narrow (`AXISBANK` ~680–940 INR; `SBIN` ~460–620 INR), so partial `sag` convergence happened to land near the 2022 mean. When retrained on 4.75 years of data (`2019–2023`, 1,120 rows) where prices ranged from ~350 INR (COVID low) to ~1,040 INR, unscaled `sag` stalled near the 2019–2023 average (~720 INR for Axis Bank, ~450 INR for SBI), yielding catastrophic out-of-time errors (`R² = -257.11` and `-73.20`). Switching `AXISBANK.BO` to closed-form `solver='auto'` (Cell 38) immediately restored convergence (`train R² = 0.9928`, `test R² = 0.4026`).

---

## 6. Evaluation Metrics

Every executed modeling cell evaluates predictions using two `scikit-learn` regression metrics (with **RMSE** derived in our documentation as $\sqrt{\text{MSE}}$ for intuitive INR interpretation):

1. **Mean Squared Error (`mean_squared_error`):**
   $$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 \qquad (\text{units: INR}^2)$$
   - Note that MSE scales quadratically with share price: a 1% error on `TCS.BO` (~3,500 INR → 35 INR error → `MSE ≈ 1,225`) produces a ~36× larger MSE than a 1% error on `SBIN.BO` (~575 INR → 5.75 INR error → `MSE ≈ 33`).
2. **Coefficient of Determination (`r2_score`):**
   $$R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$$
   - Scale-free metric comparing model error against predicting the test-set mean $\bar{y}$.
   - **Why $R^2$ Can Be Strongly Negative on Short Out-of-Time Windows:** During Oct 2023 (`n = 18`), `AXISBANK.BO` traded in a tight band (`std = 17.51 INR`, variance $\approx 289.6\text{ INR}^2$). When unscaled `Ridge(solver='sag')` predicted ~720 INR against ~994 INR actual (`MSE = 74,753.19`), $R^2 = 1 - 74753.19 / 289.6 \approx -257.11$.
3. **Derived Root Mean Squared Error (`RMSE = √MSE`):**
   - Reported alongside exact saved `MSE` in our benchmark tables to express typical forecast error directly in Indian Rupees (INR).
