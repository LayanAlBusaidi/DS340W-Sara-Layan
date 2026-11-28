from sklearn.dummy import DummyRegressor
from model_training import run_experiments


# 1. Create baseline model

def create_model():

    return DummyRegressor(strategy="median")


# 2. Train and evaluate baseline

def run(splits=None):

    return run_experiments(
        model_name="baseline",
        model_factory=create_model,
        baseline=True,
        splits=splits
    )


# 3. Run baseline model

if __name__ == "__main__":
    run()