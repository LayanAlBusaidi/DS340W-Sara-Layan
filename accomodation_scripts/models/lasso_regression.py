from sklearn.linear_model import Lasso
from model_training import run_experiments


# 1. Create Lasso Regression model

def create_model():

    return Lasso(
        alpha=0.1,
        max_iter=2000,
        tol=0.001,
        selection="random",
        random_state=42
    )


# 2. Train and evaluate Lasso Regression

def run(splits=None):

    return run_experiments(
        model_name="lasso_regression",
        model_factory=create_model,
        scale_numeric=True,
        splits=splits
    )


# 3. Run Lasso Regression model

if __name__ == "__main__":
    run()