import sys
import time
import gc
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import product
from lightgbm import early_stopping, log_evaluation

# 1. Import existing model and training functions

MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
sys.path.insert(0, str(MODELS_DIR))

from data_preparation import (
    load_data,
    validate_data,
    split_data,
    prepare_model_data,
    create_preprocessor,
    RESULTS_DIR
)

from model_training import (
    calculate_metrics,
    evaluate_booking_horizons
)

from lightgbm_model import create_model


# 2. Set experiment paths and parameters

RESULTS_FILE = RESULTS_DIR / "optimization_results.csv"
ORIGINAL_RESULTS_FILE = RESULTS_DIR / "all_model_results.csv"

FEATURE_SET = "comprehensive"

ITERATIONS = 500
EARLY_STOPPING = 50

DEPTHS = [8, 12]
NUM_LEAVES = [31, 63]
LEARNING_RATES = [0.05, 0.10]
MIN_CHILD_SAMPLES = [20, 30, 50]

CONFIGURATIONS = list(product(
    DEPTHS,
    NUM_LEAVES,
    LEARNING_RATES,
    MIN_CHILD_SAMPLES
))


# 3. Create model with selected hyperparameters

def create_tuned_model(depth, leaves, rate, min_samples):

    model = create_model()

    model.set_params(
        n_estimators=ITERATIONS,
        max_depth=depth,
        num_leaves=leaves,
        learning_rate=rate,
        min_child_samples=min_samples
    )

    return model


# 4. Train and evaluate the model

def train_tuned_model(model, data, splits):

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    preprocessor = create_preprocessor(
        data["numerical_features"],
        data["categorical_features"],
        scale_numeric=False
    )

    # Prepare training and validation features
    start_time = time.time()

    X_train_processed = preprocessor.fit_transform(X_train)

    X_validation_processed = preprocessor.transform(
        X_validation
    )

    # Train with early stopping
    model.fit(
        X_train_processed,
        y_train,
        eval_set=[
            (X_validation_processed, y_validation)
        ],
        eval_metric="rmse",
        callbacks=[
            early_stopping(
                stopping_rounds=EARLY_STOPPING,
                first_metric_only=True
            ),
            log_evaluation(period=100)
        ]
    )

    training_time = time.time() - start_time

    # Predict validation prices
    start_time = time.time()

    predictions = model.predict(
        preprocessor.transform(X_validation),
        num_iteration=model.best_iteration_
    )

    prediction_time = time.time() - start_time

    predictions = np.maximum(predictions, 0)

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid price predictions.")

    # Calculate overall metrics
    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    results = [{
        "model": "lightgbm",
        "feature_set": FEATURE_SET,
        "booking_horizon": "overall",
        "observations": len(y_validation),
        "number_of_features": len(data["features"]),
        **metrics,
        "training_time": training_time,
        "prediction_time": prediction_time
    }]

    # Evaluate booking horizons
    horizon_results = evaluate_booking_horizons(
        y_validation,
        predictions,
        splits["validation"]["booking_lead_days"]
    )

    for horizon_result in horizon_results:

        results.append({
            "model": "lightgbm",
            "feature_set": FEATURE_SET,
            "number_of_features": len(data["features"]),
            **horizon_result
        })

    print(f"\nMAE: {metrics['MAE']:.4f} EUR")
    print(f"RMSE: {metrics['RMSE']:.4f} EUR")
    print(f"R2: {metrics['R2']:.4f}")
    print(f"Best iterations: {model.best_iteration_}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.4f} seconds")

    return pd.DataFrame(results)


# 5. Load and save optimization results

def load_results():

    if RESULTS_FILE.exists():
        return pd.read_csv(RESULTS_FILE)

    return pd.DataFrame()


def save_results(new_results):

    # Preserve results from previous experiments
    results = pd.concat(
        [load_results(), new_results],
        ignore_index=True
    )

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
        (results["model"] == "lightgbm")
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
        (results["model"] == "lightgbm")
        & (results["feature_set"] == FEATURE_SET)
        & (results["experiment"].str.startswith("LGB_"))
    ].copy()

    overall = tuned[
        tuned["booking_horizon"] == "overall"
    ].copy()

    if overall.empty:
        return

    columns = [
        "experiment",
        "max_depth",
        "num_leaves",
        "learning_rate",
        "min_child_samples",
        "best_iterations",
        "MAE",
        "RMSE",
        "R2",
        "training_time"
    ]

    print("\n--- LightGBM Hyperparameter Results ---")

    print(
        overall[columns]
        .sort_values("RMSE")
        .round(4)
        .to_string(index=False)
    )

    # Compare best tuned model against original
    original = pd.read_csv(ORIGINAL_RESULTS_FILE)

    original = original[
        (original["model"] == "lightgbm")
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

    print("\n--- Original vs Best Tuned LightGBM ---")

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\n--- Best Hyperparameters by RMSE ---")

    print(f"Experiment: {best['experiment']}")
    print(f"Max depth: {best['max_depth']}")
    print(f"Number of leaves: {best['num_leaves']}")
    print(f"Learning rate: {best['learning_rate']}")
    print(f"Min child samples: {best['min_child_samples']}")
    print(f"Iterations: {best['best_iterations']}")

    # Compare extended booking horizons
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
        (f"LGB_{i:02d}", depth, leaves, rate, min_samples)
        for i, (depth, leaves, rate, min_samples)
        in enumerate(CONFIGURATIONS, start=1)
    ]

    pending = [
        experiment for experiment in experiments
        if experiment[0] not in completed
    ]

    total = len(experiments)

    print("\n--- LightGBM Grid Search ---")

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

        for experiment, depth, leaves, rate, min_samples in pending:

            print(f"\n--- Experiment {experiment} ---")
            print(f"Max depth: {depth}")
            print(f"Number of leaves: {leaves}")
            print(f"Learning rate: {rate}")
            print(f"Min child samples: {min_samples}")

            model = create_tuned_model(
                depth,
                leaves,
                rate,
                min_samples
            )

            experiment_results = train_tuned_model(
                model,
                data,
                splits
            )

            # Record experiment parameters
            experiment_results["experiment"] = experiment
            experiment_results["target_transformation"] = "none"
            experiment_results["iterations"] = ITERATIONS
            experiment_results["max_depth"] = depth
            experiment_results["num_leaves"] = leaves
            experiment_results["learning_rate"] = rate
            experiment_results["min_child_samples"] = min_samples
            experiment_results["best_iterations"] = model.best_iteration_

            results = save_results(experiment_results)

            completed.add(experiment)

            completed_count = sum(
                config[0] in completed
                for config in experiments
            )

            print(f"\nCompleted: {completed_count}/{total}")
            print(f"Saved results for {experiment}")

            del model
            del experiment_results
            gc.collect()

        del data
        del splits
        gc.collect()

    else:

        print("All LightGBM experiments are already completed.")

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