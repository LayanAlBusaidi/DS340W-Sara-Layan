import sys
import time
import gc
import pandas as pd

from pathlib import Path
from itertools import product
from catboost import CatBoostRegressor

# 1. Import existing model and training functions

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
sys.path.insert(0, str(MODELS_DIR))

from data_preparation import (
    load_data,
    validate_data,
    split_data,
    prepare_model_data,
    RESULTS_DIR
)

from model_training import train_model
from catboost_model import create_model


# 2. Set experiment paths and parameters

RESULTS_FILE = RESULTS_DIR / "optimization_results.csv"
ORIGINAL_RESULTS_FILE = RESULTS_DIR / "all_model_results.csv"

FEATURE_SET = "comprehensive"

ITERATIONS = 500
EARLY_STOPPING = 50

DEPTHS = [6, 8]
LEARNING_RATES = [0.05, 0.10]
L2_VALUES = [3, 5, 7]

CONFIGURATIONS = list(product(
    DEPTHS,
    LEARNING_RATES,
    L2_VALUES
))


# 3. Enable early stopping in the existing training pipeline

class TuningCatBoost(CatBoostRegressor):

    def set_validation_data(self, X_validation, y_validation):

        self.validation_data = (
            X_validation,
            y_validation
        )

    def fit(self, X, y, **kwargs):

        return super().fit(
            X,
            y,
            eval_set=self.validation_data,
            early_stopping_rounds=EARLY_STOPPING,
            use_best_model=True,
            **kwargs
        )


# 4. Create a model with selected hyperparameters

def create_tuned_model(depth, learning_rate, l2_leaf_reg):

    params = create_model().get_params()

    params.update({
        "iterations": ITERATIONS,
        "depth": depth,
        "learning_rate": learning_rate,
        "l2_leaf_reg": l2_leaf_reg,
        "verbose": 100
    })

    return TuningCatBoost(**params)


# 5. Load and save optimization results

def load_results():

    if RESULTS_FILE.exists():
        return pd.read_csv(RESULTS_FILE)

    return pd.DataFrame()


def save_results(results):

    results = results.drop_duplicates(
        subset=[
            "model",
            "experiment",
            "feature_set",
            "booking_horizon"
        ],
        keep="last"
    )

    temporary_file = RESULTS_FILE.with_suffix(".tmp")

    results.to_csv(temporary_file, index=False)

    temporary_file.replace(RESULTS_FILE)

    return results


# 6. Identify completed experiments

def get_completed_experiments(results):

    if results.empty:
        return set()

    completed = results[
        (results["model"] == "catboost")
        & (results["feature_set"] == FEATURE_SET)
    ]

    expected_horizons = {
        "overall",
        "immediate",
        "short_term",
        "medium_term",
        "long_term",
        "extended"
    }

    return {
        experiment
        for experiment, group in completed.groupby("experiment")
        if expected_horizons.issubset(
            set(group["booking_horizon"])
        )
    }


# 7. Compare tuning results

def compare_results(results):

    tuned = results[
        (results["model"] == "catboost")
        & (results["feature_set"] == FEATURE_SET)
        & (results["experiment"].str.startswith("CAT_"))
    ].copy()

    overall = tuned[
        tuned["booking_horizon"] == "overall"
    ].copy()

    if overall.empty:
        return

    columns = [
        "experiment",
        "depth",
        "learning_rate",
        "l2_leaf_reg",
        "best_iterations",
        "MAE",
        "RMSE",
        "R2",
        "training_time"
    ]

    print("\n--- CatBoost Hyperparameter Results ---")

    print(
        overall[columns]
        .sort_values("RMSE")
        .round(4)
        .to_string(index=False)
    )

    # Compare the best model against the original

    original = pd.read_csv(ORIGINAL_RESULTS_FILE)

    original = original[
        (original["model"] == "catboost")
        & (original["feature_set"] == FEATURE_SET)
        & (original["booking_horizon"] == "overall")
    ].iloc[0]

    best = overall.loc[overall["RMSE"].idxmin()]

    comparison = pd.DataFrame([
        {
            "configuration": "Original",
            "MAE": original["MAE"],
            "RMSE": original["RMSE"],
            "R2": original["R2"]
        },
        {
            "configuration": best["experiment"],
            "MAE": best["MAE"],
            "RMSE": best["RMSE"],
            "R2": best["R2"]
        }
    ])

    print("\n--- Original vs Best Tuned CatBoost ---")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\n--- Best Hyperparameters by RMSE ---")

    print(f"Experiment: {best['experiment']}")
    print(f"Depth: {best['depth']}")
    print(f"Learning rate: {best['learning_rate']}")
    print(f"L2 regularization: {best['l2_leaf_reg']}")
    print(f"Iterations: {best['best_iterations']}")

    # Compare extended booking horizon performance

    extended = tuned[
        tuned["booking_horizon"] == "extended"
    ]

    print("\n--- Extended Booking Horizon Results ---")

    print(
        extended[[
            "experiment",
            "MAE",
            "RMSE",
            "R2"
        ]]
        .sort_values("RMSE")
        .round(4)
        .to_string(index=False)
    )


# 8. Run all hyperparameter combinations

def main():

    start_time = time.time()

    results = load_results()
    completed = get_completed_experiments(results)

    experiments = [
        (f"CAT_{i:02d}", depth, rate, l2)
        for i, (depth, rate, l2)
        in enumerate(CONFIGURATIONS, start=1)
    ]

    pending = [
        experiment for experiment in experiments
        if experiment[0] not in completed
    ]

    total = len(experiments)

    print("\n--- CatBoost Grid Search ---")

    print(f"Total experiments: {total}")
    print(f"Completed: {total - len(pending)}")
    print(f"Remaining: {len(pending)}")

    if pending:

        df = load_data()
        validate_data(df)

        splits = split_data(df)

        del df
        gc.collect()

        data = prepare_model_data(
            splits,
            feature_set=FEATURE_SET
        )

        X_validation = data["X_validation"]
        y_validation = data["y_validation"]

        del data
        gc.collect()

        for experiment, depth, rate, l2 in pending:

            print(f"\n--- Experiment {experiment} ---")
            print(f"Depth: {depth}")
            print(f"Learning rate: {rate}")
            print(f"L2 regularization: {l2}")

            estimator = create_tuned_model(
                depth,
                rate,
                l2
            )

            estimator.set_validation_data(
                X_validation,
                y_validation
            )

            # Reuse the original training function

            experiment_results = train_model(
                model_name="catboost",
                estimator=estimator,
                splits=splits,
                feature_set=FEATURE_SET,
                native_categorical=True
            )

            # Record experiment parameters

            experiment_results["experiment"] = experiment
            experiment_results["target_transformation"] = "none"
            experiment_results["iterations"] = ITERATIONS
            experiment_results["depth"] = depth
            experiment_results["learning_rate"] = rate
            experiment_results["l2_leaf_reg"] = l2
            experiment_results["best_iterations"] = estimator.tree_count_

            results = pd.concat(
                [results, experiment_results],
                ignore_index=True
            )

            results = save_results(results)

            completed.add(experiment)

            completed_count = sum(
                config[0] in completed
                for config in experiments
            )

            print(
                f"\nCompleted: {completed_count}/{total}"
            )

            print(f"Saved results for {experiment}")

            del estimator
            del experiment_results
            gc.collect()

    else:

        print("All CatBoost experiments are already completed.")

    # 9. Display final results

    compare_results(results)

    execution_time = time.time() - start_time

    print("\n--- Tuning Summary ---")

    print(
        f"Total execution time: "
        f"{execution_time / 60:.2f} minutes"
    )

    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()