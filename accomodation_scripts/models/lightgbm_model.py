# Required package:
# python -m pip install lightgbm

from lightgbm import LGBMRegressor
from model_training import run_experiments


# 1. Create LightGBM model

def create_model():

    return LGBMRegressor(
        objective="regression",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=8,
        min_child_samples=30,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        n_jobs=4,
        random_state=42,
        verbosity=-1
    )


# 2. Train and evaluate LightGBM

def run(splits=None):

    return run_experiments(
        model_name="lightgbm",
        model_factory=create_model,
        scale_numeric=False,
        splits=splits
    )


# 3. Run LightGBM model

if __name__ == "__main__":
    run()