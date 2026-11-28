from sklearn.tree import DecisionTreeRegressor
from model_training import run_experiments


# 1. Create Decision Tree model

def create_model():

    return DecisionTreeRegressor(
        max_depth=15,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42
    )


# 2. Train and evaluate Decision Tree

def run(splits=None):

    return run_experiments(
        model_name="decision_tree",
        model_factory=create_model,
        scale_numeric=False,
        splits=splits
    )


# 3. Run Decision Tree model

if __name__ == "__main__":
    run()