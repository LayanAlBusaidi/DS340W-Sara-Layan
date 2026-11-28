from sklearn.linear_model import Ridge
from model_training import run_experiments


# 1. Create Ridge Regression model

def create_model():

    return Ridge(
        alpha=1.0,
        solver="lsqr",
        max_iter=5000,
        tol=0.0001
    )


# 2. Train and evaluate Ridge Regression

def run(splits=None):

    return run_experiments(
        model_name="ridge_regression",
        model_factory=create_model,
        scale_numeric=True,
        splits=splits
    )


# 3. Run Ridge Regression model

if __name__ == "__main__":
    run()