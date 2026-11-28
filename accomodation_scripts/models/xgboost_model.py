# Required package:
# python -m pip install xgboost

from xgboost import XGBRegressor
from model_training import run_experiments


# 1. Create XGBoost model

def create_model():

    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        tree_method="hist",
        n_jobs=4,
        random_state=42,
        verbosity=0
    )


# 2. Train and evaluate XGBoost

def run(splits=None):

    return run_experiments(
        model_name="xgboost",
        model_factory=create_model,
        scale_numeric=False,
        splits=splits
    )


# 3. Run XGBoost model

if __name__ == "__main__":
    run()