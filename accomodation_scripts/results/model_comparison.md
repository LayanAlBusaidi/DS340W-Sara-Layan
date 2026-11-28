# Accommodation Model Comparison

Initial validation results for all accommodation models.

The baseline uses zero features and is repeated in each table for comparison.

## Table 1. Model Performance - Basic Feature Set (4 Features)

| Model             | MAE (EUR)   | RMSE (EUR)   | R²      | Training (s)   | Prediction (s)   |
|:------------------|:------------|:-------------|:--------|:---------------|:-----------------|
| Baseline          | 135.52      | 292.51       | -0.0656 | 0.02           | 0.0011           |
| Linear Regression | 111.18      | 234.79       | 0.3134  | 6.66           | 0.2124           |
| Ridge Regression  | 111.19      | 234.80       | 0.3134  | 3.08           | 0.1133           |
| Lasso Regression  | 110.75      | 235.28       | 0.3106  | 11.07          | 0.2615           |
| Decision Tree     | 104.37      | 223.23       | 0.3794  | 23.25          | 0.2639           |
| Random Forest     | 103.39      | 221.43       | 0.3893  | 179.01         | 0.7355           |
| XGBoost           | 97.69       | 217.13       | 0.4128  | 10.90          | 0.4544           |
| CatBoost          | 97.34       | 218.00       | 0.4081  | 61.60          | 0.1735           |
| LightGBM          | 96.91       | 216.45       | 0.4165  | 6.77           | 1.2290           |

## Table 2. Model Performance - Temporal Feature Set (15 Features)

| Model             | MAE (EUR)   | RMSE (EUR)   | R²      | Training (s)   | Prediction (s)   |
|:------------------|:------------|:-------------|:--------|:---------------|:-----------------|
| Baseline          | 135.52      | 292.51       | -0.0656 | 0.02           | 0.0011           |
| Linear Regression | 111.04      | 234.28       | 0.3164  | 16.69          | 0.4520           |
| Ridge Regression  | 111.06      | 234.30       | 0.3163  | 6.40           | 0.2893           |
| Lasso Regression  | 110.66      | 234.80       | 0.3134  | 31.21          | 0.5281           |
| Decision Tree     | 103.58      | 221.71       | 0.3878  | 133.23         | 0.5235           |
| Random Forest     | 101.89      | 218.33       | 0.4063  | 655.07         | 2.0420           |
| XGBoost           | 96.26       | 213.89       | 0.4302  | 17.58          | 0.7740           |
| CatBoost          | 96.34       | 215.65       | 0.4208  | 75.33          | 0.2646           |
| LightGBM          | 95.49       | 213.00       | 0.4350  | 10.62          | 1.4121           |

## Table 3. Model Performance - Comprehensive Feature Set (56 Features)

| Model             | MAE (EUR)   | RMSE (EUR)   | R²      | Training (s)   | Prediction (s)   |
|:------------------|:------------|:-------------|:--------|:---------------|:-----------------|
| Baseline          | 135.52      | 292.51       | -0.0656 | 0.02           | 0.0011           |
| Linear Regression | 98.61       | 211.15       | 0.4447  | 186.73         | 0.8560           |
| Ridge Regression  | 98.63       | 211.33       | 0.4438  | 48.64          | 0.8630           |
| Lasso Regression  | 101.02      | 216.30       | 0.4173  | 155.00         | 1.9826           |
| Decision Tree     | 87.41       | 199.63       | 0.5037  | 406.91         | 1.6406           |
| Random Forest     | 82.21       | 188.41       | 0.5579  | 45,501.03      | 2.3968           |
| XGBoost           | 79.89       | 183.21       | 0.5819  | 33.93          | 1.3113           |
| CatBoost          | 78.87       | 185.31       | 0.5723  | 155.58         | 0.4348           |
| LightGBM          | 79.24       | 182.77       | 0.5840  | 24.81          | 2.1223           |
