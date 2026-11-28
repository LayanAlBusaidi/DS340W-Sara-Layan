from sklearn.ensemble import RandomForestRegressor
from model_training import run_experiments


# 1. Create Random Forest model

def create_model():

    return RandomForestRegressor(
        n_estimators=50,
        max_depth=15,
        min_samples_split=20,
        min_samples_leaf=10,
        max_features=0.5,
        max_samples=0.5,
        bootstrap=True,
        n_jobs=2,
        random_state=42
    )


# 2. Train and evaluate Random Forest

def run(splits=None):

    return run_experiments(
        model_name="random_forest",
        model_factory=create_model,
        scale_numeric=False,
        splits=splits
    )


# 3. Run Random Forest model

if __name__ == "__main__":
    run()