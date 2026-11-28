from sklearn.linear_model import LinearRegression
from model_training import run_experiments


# 1. Create Linear Regression model

def create_model():

    return LinearRegression()


# 2. Train and evaluate Linear Regression

def run(splits=None):

    return run_experiments(
        model_name="linear_regression",
        model_factory=create_model,
        scale_numeric=True,
        splits=splits
    )


# 3. Run Linear Regression model

if __name__ == "__main__":
    run()