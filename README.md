# Credit Default Prediction (American Express, Kaggle)

Predicting whether a credit card customer will default, using the [American Express - Default Prediction](https://www.kaggle.com/competitions/amex-default-prediction) competition data. The project has two notebooks: a PySpark data-preparation pipeline that turns ~5.5M monthly statement rows into one row per customer, and a modeling notebook that trains and compares three gradient-boosted tree models (CatBoost, LightGBM, XGBoost) using the competition's custom metric.

## Repository contents

| File | Environment | Purpose |
|---|---|---|
| `Data Preparation.ipynb` | Kaggle (PySpark, CPU) | Cleans, imputes and aggregates the raw train/test statement data into customer-level feature tables (`model.csv`, `test_data.csv`) |
| `Model Development.ipynb` | Google Colab (CPU) | Trains CatBoost, LightGBM and XGBoost, evaluates them with the Amex metric, and starts an ensemble and submission step |

## Dataset

Source: Kaggle competition `amex-default-prediction` (`train_data.csv`, `train_labels.csv`, `test_data.csv`).

- Raw training data: **5,531,451 rows x 190 columns** (multiple monthly statements per customer, keyed by `customer_ID` and statement date `S_2`).
- After aggregation: **458,913 customers x 160 columns** (plus `target`).
- Class balance: about **25.9%** of customers are positive (default).

## Pipeline

### 1. Data preparation (`Data Preparation.ipynb`)

Run for both the training and test data:

1. **Load** the CSV with Spark (8 GB driver memory, adaptive query execution).
2. **Normalize missing values**: convert float/double `NaN` to nulls.
3. **Drop sparse columns** (training only): remove columns with >= 50% missing values, 190 -> 160 columns. The test set is restricted to the same retained columns.
4. **Time-aware imputation**: for each customer, fill a missing value with the nearest known value in time (previous or next statement, whichever is closer by date). Done in batches of 25 columns with Parquet checkpoints to keep Spark query plans small.
5. **Global fallback imputation**: remaining nulls are filled with the column mean (numeric) or mode (categorical). Verified 0 rows with missing values afterward.
6. **Date feature**: `S_2` is converted to the number of days since the customer's previous statement.
7. **Customer-level aggregation**: group by `customer_ID`; numeric columns become their **standard deviation** across statements (a volatility feature) and non-numeric columns become their **mode**.
8. **Merge labels** (`train_labels.csv`) and export `model.csv` (train) and `test_data.csv` (test).

### 2. Modeling (`Model Development.ipynb`)

- Loads `model.csv` / `test_data.csv`, fills any residual missing values (mode / 0), and casts object columns to `category`.
- **80/20 stratified split** (`random_state=42`); both splits keep the ~25.89% positive rate.
- Implements the competition's **Amex metric**: the mean of the normalized weighted Gini and the top-4% captured rate (negatives weighted 20x), with wrappers for each library's custom-metric API.
- Models (all with learning rate 0.03, up to 3000 rounds, early stopping after 150 rounds):

| Model | Key settings | Best validation Amex metric |
|---|---|---|
| CatBoost | depth 8, native categorical features | **0.7484** (iteration 1374) |
| LightGBM | 63 leaves, subsample/colsample 0.8 | **0.7467** (iteration 769) |
| XGBoost | depth 8, hist, categorical enabled | see known issues |

- Validation probabilities of CatBoost and LightGBM are almost identical (Pearson 0.994); XGBoost is less correlated with either (about 0.915), so it may add diversity to an ensemble.

## Getting started

```bash
pip install catboost lightgbm xgboost scikit-learn pandas numpy pyspark
```

1. Download the competition data from Kaggle.
2. Run `Data Preparation.ipynb` (Kaggle notebook recommended; Spark needs substantial memory). It produces `model.csv` and `test_data.csv`.
3. Upload both CSVs to Google Drive and update the paths at the top of `Model Development.ipynb`
   (`/content/drive/MyDrive/Projects/Default Prediction/`).
4. Run `Model Development.ipynb` on a CPU runtime. CatBoost training alone took roughly 50 minutes in the recorded run.

## Known issues and next steps

This is a work in progress. Things to fix before relying on the results:

- **XGBoost metric bug**: `xgb_amex_metric` has the argument order of the older API, so the metric compares the labels with themselves and reports a constant 1.0. This makes early stopping meaningless and the model stops after about 150 rounds. Use the `(y_true, y_pred)` signature (like the LightGBM version) instead of reading the global `y_test`.
- **Blend**: np.maximum with three arguments still isn't a true three-way maximum. The XGBoost probabilities get overwritten, so the blend is effectively CatBoost and LightGBM only.
- **Threshold**: it is tuned on the training data, so the F1 is likely too optimistic. Use the validation split instead.
- **Time-series imputation for multi-record customers**: the current nearest-in-time fill only copies the closest known value. Replace or extend it with methods that use the customer's trajectory.
- **Separate models for single-record vs. multi-record customers**: customers with only one statement have no history to aggregate. Their standard-deviation features are undefined (null) and end up filled with a global mean or 0, and their S_2 gap feature is always 0. For single-record customers, train a separate model on the raw values of that one statement. Route test customers to the right model by their record count, and compare against a single shared model to confirm the split helps.

## Tech stack

Python, PySpark, pandas, NumPy, scikit-learn, CatBoost, LightGBM, XGBoost.

## Acknowledgments

Data and evaluation metric from the American Express Default Prediction Kaggle competition.
