# Student Study Hours vs Scores — Regression

Predicting a student's exam **Score** from the number of **Hours studied**, comparing
**Linear Regression** vs **Polynomial Regression** using a scikit-learn `Pipeline`.

## Dataset

`student-studyhrs.csv` — 25 rows, 2 columns:

| Column | Type | Description |
|---|---|---|
| `Hours` | float | Hours spent studying |
| `Scores` | int | Exam score obtained |

No missing values, no duplicates.

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy matplotlib scikit-learn jupyter
   ```
2. Place `student-studyhrs.csv` in the same folder as the notebook.
3. Open and run all cells:
   ```bash
   jupyter notebook Student_Study_Hours_Regression.ipynb
   ```
4. The last cell prompts for input (`Enter number of study hours:`) and prints a predicted score.

## Pipeline Steps Explained

1. **Import libraries** — `pandas`/`numpy` for data handling, `matplotlib` for plotting,
   `scikit-learn` modules for splitting, pipelines, scaling, regression, and metrics.

2. **Load & explore** — read the CSV into a DataFrame, check `.info()`, and confirm there
   are no missing values or duplicate rows (`isnull().sum()`, `duplicated().sum()`).

3. **Features & target, train/test split** — `X = df[['Hours']]` (kept as a DataFrame,
   not a Series, since scikit-learn expects 2D input for features), `y = df['Scores']`.
   `train_test_split(test_size=0.2, random_state=42)` reserves 20% of rows to evaluate
   the model on data it never trained on; `random_state=42` makes the split reproducible.

4. **Preprocessing pipeline (`num_pipeline`)** — even though this dataset has no missing
   values today, `SimpleImputer(strategy="median")` is included as good practice for
   robustness against future/messier data. `StandardScaler()` scales `Hours` to mean 0,
   std 1 — this matters once polynomial features are introduced later, since multiplying
   unscaled numbers together can produce disproportionately large values.

5. **Model A — Linear Regression pipeline** — chains `num_pipeline` (impute + scale) into
   `LinearRegression()`. `.fit(X_train, y_train)` runs both stages in one call: prepares
   the data, then trains the model. `.predict(X_test)` generates predictions on unseen
   data, and `r2_score` / `mean_squared_error` (square-rooted into RMSE) measure accuracy.

6. **Model B — Polynomial Regression pipeline (degree=2)** — same idea, but inserts
   `PolynomialFeatures(degree=2, include_bias=False)` between preprocessing and the model.
   This generates `Hours²` in addition to `Hours`, letting the (still linear) model fit a
   curved relationship if one exists. `include_bias=False` skips an all-ones column, since
   `LinearRegression()` already fits its own intercept.

7. **Compare models** — both pipelines are evaluated on the same `X_test`/`y_test` using
   R² (higher = better, 1.0 = perfect) and RMSE (lower = better, in the same units as
   `Scores`).

8. **Final predictive function** — `best_pipeline = linear_pipeline if r2_linear >= r2_poly
   else poly_pipeline` automatically selects the stronger model. `predict_score(hours)`
   wraps a single hours value into a one-row DataFrame (matching the training column name
   `"Hours"` exactly) and returns `best_pipeline.predict(...)[0]`.

9. **New user input** — collects a live `Hours` value via `input()`, converts it to
   `float`, and passes it through `predict_score()` to print a predicted score.

## Results

| Model | R² | RMSE |
|---|---|---|
| Linear Regression | 0.9678 | 4.3524 |
| Polynomial Regression (deg=2) | 0.9642 | 4.5899 |

**Winner: Linear Regression** — slightly higher R², lower RMSE. The Hours-vs-Scores
relationship is essentially a straight line, so adding polynomial terms adds unnecessary
complexity without improving fit (and risks overfitting on this small, 25-row dataset).

## Example Prediction

```
Enter number of study hours: 12
Predicted Score for 12.0 hours of study: 119.01
```

*(Note: 12 hours is far outside the training data's range of ~1–9 hours, so this
prediction is an extrapolation and should be treated with caution — the model has never
seen study times that high.)*
