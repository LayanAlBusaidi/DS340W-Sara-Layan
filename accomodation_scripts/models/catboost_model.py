# Required package:
# python -m pip install catboost

from catboost import CatBoostRegressor
from model_training import run_experiments


# 1. Create CatBoost model

def create_model():

    return CatBoostRegressor(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        loss_function="RMSE",
        l2_leaf_reg=3,
        random_seed=42,
        thread_count=4,
        verbose=50,
        allow_writing_files=False
    )


# 2. Train and evaluate CatBoost

def run(splits=None):

    return run_experiments(
        model_name="catboost",
        model_factory=create_model,
        scale_numeric=False,
        native_categorical=True,
        splits=splits
    )


# 3. Run CatBoost model

if __name__ == "__main__":
    run()