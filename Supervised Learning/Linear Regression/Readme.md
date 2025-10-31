# README.md — Linear Regression (Hands‑On)

## What is Linear Regression?

Linear regression models the relationship between a **numerical target** (y) and one or more **features** (X) as a linear combination:

(\hat{y} = w_0 + w_1 x_1 + w_2 x_2 + \cdots + w_p x_p)

It estimates the coefficients (w) to minimize the **mean squared error (MSE)** between predictions and true values. It’s fast, interpretable, and a strong baseline for many regression problems.

### Common Loss / Objective

* **MSE**: (\frac{1}{n} \sum_i (y_i - \hat{y}_i)^2)
* **RMSE**: (\sqrt{\text{MSE}}) — same units as the target
* **MAE**: average absolute error, robust to outliers
* **R²**: proportion of variance explained

### Fitting Methods

* **Normal Equation (OLS/Closed‑form)**: exact solution using linear algebra.
* **Gradient Descent**: iterative optimization; useful for huge datasets or custom losses.

### Regularization (to reduce overfitting)

* **Ridge** (L2): shrinks coefficients toward zero.
* **Lasso** (L1): can drive some coefficients exactly to zero (feature selection).
* **ElasticNet**: combination of L1 + L2.

### Key Assumptions (diagnostics, not hard requirements)

* Linearity, independent errors, homoscedasticity (constant variance), and roughly normal residuals.
* In practice, **feature engineering**, **transformations** (e.g., log‑target), and **robust validation** matter more than perfectly meeting assumptions.

---

## Kaggle Dataset (House Prices)

We’ll use the classic Kaggle competition:

* **House Prices – Advanced Regression Techniques**
  [https://www.kaggle.com/c/house-prices-advanced-regression-techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)

Download `train.csv` (and optionally `test.csv`) and place them in a `data/` folder at the project root.

---

## Project Structure

```
linear-regression-house-prices/
├─ data/
│  ├─ train.csv
│  └─ test.csv        # optional for batch predictions
├─ pipeline.py        # end-to-end training & evaluation
├─ README.md          # this file
└─ models/
   └─ house_price_ridge.joblib   # saved after training
```

---

## How the Pipeline Works

1. **Load data** → `train.csv`
2. **Split** into train/validation (with cross‑validation inside)
3. **Column-wise preprocessing** via `ColumnTransformer`:

   * Numeric: median imputation → standardization
   * Categorical: most‑frequent imputation → one‑hot encode (handle unknowns)
4. **Model**: `RidgeCV` wrapped in `TransformedTargetRegressor` with a **log1p** transform on `SalePrice` (stabilizes variance & reduces skew).
5. **Validation**: cross‑validated **RMSE** (lower is better)
6. **Fit on full training set** and **save** pipeline to `models/house_price_ridge.joblib`

Why RidgeCV? Strong baseline that’s:

* Stable with many one‑hot features
* Auto‑tunes regularization via cross‑validation
* Fast and interpretable

---

## Quickstart

```bash
# 1) Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 2) Install requirements
pip install -U pandas numpy scikit-learn joblib

# 3) Run training (expects data/train.csv)
python pipeline.py --data_path data/train.csv --target SalePrice --save_path models/house_price_ridge.joblib

# 4) (Optional) Predict on test.csv
python pipeline.py --predict_path data/test.csv --model_path models/house_price_ridge.joblib --output_path predictions.csv
```

---

## What to Look At After Training

* **CV RMSE** printed in the console
* **Saved model** in `models/`
* **Predictions file** (if you passed `--predict_path`), ready to post‑process for Kaggle submission

---

## Extensions (next steps)

* Try **LassoCV** and **ElasticNetCV**
* Add **feature crosses** (e.g., `OverallQual * GrLivArea`)
* Add **nonlinear features** (log of skewed numeric columns)
* Use **target encoding** for high‑cardinality categoricals
* Compare with **tree‑based models** (RandomForest, XGBoost, LightGBM)

---

