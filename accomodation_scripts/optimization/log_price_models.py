import sys
import time
import gc
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline

# 1. Import existing model scripts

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

import catboost_model
import lightgbm_model


# 2. Set results paths

ORIGINAL_RESULTS_FILE = RESULTS_DIR / "all_model_results.csv"
OPTIMIZATION_RESULTS_FILE = RESULTS_DIR / "optimization_results.csv"

FEATURE_SET = "comprehensive"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# 3. Define selected models

MODELS = [
    {
        "name": "catboost",
        "factory": catboost_model.create_model,
        "native_categorical": True
    },
    {
        "name": "lightgbm",
        "factory": lightgbm_model.create_model,
        "native_categorical": False
    }
]


# 4. Train models using log-transformed prices

def train_log_model(model_config, data, splits):

    model_name = model_config["name"]

    print(f"\n--- Training {model_name} with log transformation ---")

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_validation = data["X_validation"]
    y_validation = data["y_validation"]

    numerical_features = data["numerical_features"]
    categorical_features = data["categorical_features"]

    estimator = model_config["factory"]()

    # Prepare categorical and numerical features
    if model_config["native_categorical"]:

        estimator.set_params(
            cat_features=categorical_features
        )

        model = estimator

    else:

        preprocessor = create_preprocessor(
            numerical_features,
            categorical_features,
            scale_numeric=False
        )

        model = Pipeline([
            ("preprocessor", preprocessor),
            ("regressor", estimator)
        ])

    # Transform training prices
    y_train_log = np.log1p(y_train)

    # Train the model
    start_time = time.time()

    model.fit(X_train, y_train_log)

    training_time = time.time() - start_time

    # Predict and convert prices back to euros
    start_time = time.time()

    log_predictions = model.predict(X_validation)

    predictions = np.expm1(log_predictions)

    prediction_time = time.time() - start_time

    # Prevent negative price predictions
    predictions = np.maximum(predictions, 0)

    # Check prediction validity
    if not np.isfinite(predictions).all():

        raise ValueError(
            f"{model_name} produced invalid price predictions."
        )

    # Calculate overall validation metrics
    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    results = [{
        "model": model_name,
        "experiment": "log_transformation",
        "target_transformation": "log1p",
        "feature_set": FEATURE_SET,
        "booking_horizon": "overall",
        "observations": len(y_validation),
        "number_of_features": len(data["features"]),
        **metrics,
        "training_time": training_time,
        "prediction_time": prediction_time
    }]

    # Evaluate each booking horizon
    horizon_results = evaluate_booking_horizons(
        y_validation,
        predictions,
        splits["validation"]["booking_lead_days"]
    )

    for horizon_result in horizon_results:

        results.append({
            "model": model_name,
            "experiment": "log_transformation",
            "target_transformation": "log1p",
            "feature_set": FEATURE_SET,
            "number_of_features": len(data["features"]),
            **horizon_result
        })

    # Display overall performance
    print(f"\nModel: {model_name}")
    print(f"Feature set: {FEATURE_SET}")
    print(f"Number of features: {len(data['features'])}")
    print("Target transformation: log1p")
    print(f"MAE: {metrics['MAE']:.4f} EUR")
    print(f"RMSE: {metrics['RMSE']:.4f} EUR")
    print(f"R2: {metrics['R2']:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.4f} seconds")

    results_df = pd.DataFrame(results)

    # Display booking horizon performance
    print("\n--- Booking Horizon Results ---")

    print(
        results_df.loc[
            results_df["booking_horizon"] != "overall",
            [
                "booking_horizon",
                "observations",
                "MAE",
                "RMSE",
                "R2"
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return results_df


# 5. Load previous optimization results

def load_results():

    if OPTIMIZATION_RESULTS_FILE.exists():

        return pd.read_csv(OPTIMIZATION_RESULTS_FILE)

    return pd.DataFrame()


# 6. Save optimization results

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

    temporary_file = OPTIMIZATION_RESULTS_FILE.with_suffix(".tmp")

    results.to_csv(
        temporary_file,
        index=False
    )

    temporary_file.replace(OPTIMIZATION_RESULTS_FILE)

    return results


# 7. Identify completed experiments

def get_completed_experiments(results):

    if results.empty:

        return set()

    completed = results[
        (results["experiment"] == "log_transformation")
        & (results["feature_set"] == FEATURE_SET)
        & (results["booking_horizon"] == "overall")
    ]

    return set(completed["model"])


# 8. Compare original and transformed models

def compare_results(results):

    original = pd.read_csv(ORIGINAL_RESULTS_FILE)

    original = original[
        (original["model"].isin(["catboost", "lightgbm"]))
        & (original["feature_set"] == FEATURE_SET)
    ].copy()

    original["experiment"] = "original"
    original["target_transformation"] = "none"

    transformed = results[
        (results["experiment"] == "log_transformation")
        & (results["feature_set"] == FEATURE_SET)
        & (results["model"].isin(["catboost", "lightgbm"]))
    ].copy()

    comparison = pd.concat(
        [original, transformed],
        ignore_index=True
    )

    # Compare overall performance
    overall = comparison[
        comparison["booking_horizon"] == "overall"
    ].copy()

    print("\n--- Overall Performance Comparison ---")

    columns = [
        "model",
        "target_transformation",
        "MAE",
        "RMSE",
        "R2",
        "training_time",
        "prediction_time"
    ]

    print(
        overall[columns]
        .sort_values(
            ["model", "target_transformation"],
            ascending=[True, False]
        )
        .round(4)
        .to_string(index=False)
    )

    # Compare performance across booking horizons
    horizons = comparison[
        comparison["booking_horizon"] != "overall"
    ]

    horizon_table = horizons.pivot(
        index=["model", "target_transformation"],
        columns="booking_horizon",
        values="MAE"
    )

    horizon_table = horizon_table.reindex(
        columns=[
            "immediate",
            "short_term",
            "medium_term",
            "long_term",
            "extended"
        ]
    )

    print("\n--- Booking Horizon MAE Comparison ---")

    print(
        horizon_table
        .round(4)
        .to_string()
    )

    # Compare extended booking horizon performance
    extended = comparison[
        comparison["booking_horizon"] == "extended"
    ]

    print("\n--- Extended Booking Horizon Comparison ---")

    print(
        extended[
            [
                "model",
                "target_transformation",
                "observations",
                "MAE",
                "RMSE",
                "R2"
            ]
        ]
        .sort_values("MAE")
        .round(4)
        .to_string(index=False)
    )

    # Calculate improvements over original models
    print("\n--- Improvement from Log Transformation ---")

    for model_name in ["catboost", "lightgbm"]:

        original_row = overall[
            (overall["model"] == model_name)
            & (overall["target_transformation"] == "none")
        ]

        log_row = overall[
            (overall["model"] == model_name)
            & (overall["target_transformation"] == "log1p")
        ]

        if original_row.empty or log_row.empty:

            continue

        original_row = original_row.iloc[0]
        log_row = log_row.iloc[0]

        mae_improvement = (
            (original_row["MAE"] - log_row["MAE"])
            / original_row["MAE"]
        ) * 100

        rmse_improvement = (
            (original_row["RMSE"] - log_row["RMSE"])
            / original_row["RMSE"]
        ) * 100

        r2_change = (
            log_row["R2"] - original_row["R2"]
        )

        print(f"\nModel: {model_name}")
        print(f"MAE improvement: {mae_improvement:+.2f}%")
        print(f"RMSE improvement: {rmse_improvement:+.2f}%")
        print(f"R2 change: {r2_change:+.4f}")

        # Calculate extended horizon improvements
        original_extended = extended[
            (extended["model"] == model_name)
            & (extended["target_transformation"] == "none")
        ]

        log_extended = extended[
            (extended["model"] == model_name)
            & (extended["target_transformation"] == "log1p")
        ]

        if not original_extended.empty and not log_extended.empty:

            original_extended = original_extended.iloc[0]
            log_extended = log_extended.iloc[0]

            extended_mae_improvement = (
                (
                    original_extended["MAE"]
                    - log_extended["MAE"]
                )
                / original_extended["MAE"]
            ) * 100

            extended_rmse_improvement = (
                (
                    original_extended["RMSE"]
                    - log_extended["RMSE"]
                )
                / original_extended["RMSE"]
            ) * 100

            extended_r2_change = (
                log_extended["R2"]
                - original_extended["R2"]
            )

            print(
                f"Extended MAE improvement: "
                f"{extended_mae_improvement:+.2f}%"
            )

            print(
                f"Extended RMSE improvement: "
                f"{extended_rmse_improvement:+.2f}%"
            )

            print(
                f"Extended R2 change: "
                f"{extended_r2_change:+.4f}"
            )

    # Identify the best configurations
    best_mae = overall.loc[overall["MAE"].idxmin()]
    best_rmse = overall.loc[overall["RMSE"].idxmin()]
    best_r2 = overall.loc[overall["R2"].idxmax()]

    print("\n--- Best Overall Configurations ---")

    print(
        f"Lowest MAE: {best_mae['model']} "
        f"({best_mae['target_transformation']}) - "
        f"{best_mae['MAE']:.4f} EUR"
    )

    print(
        f"Lowest RMSE: {best_rmse['model']} "
        f"({best_rmse['target_transformation']}) - "
        f"{best_rmse['RMSE']:.4f} EUR"
    )

    print(
        f"Highest R2: {best_r2['model']} "
        f"({best_r2['target_transformation']}) - "
        f"{best_r2['R2']:.4f}"
    )


# 9. Run log price experiments

def main():

    start_time = time.time()

    # Check that original results are available
    if not ORIGINAL_RESULTS_FILE.exists():

        raise FileNotFoundError(
            f"Original results not found: {ORIGINAL_RESULTS_FILE}"
        )

    results = load_results()

    completed = get_completed_experiments(results)

    pending_models = [
        model for model in MODELS
        if model["name"] not in completed
    ]

    print("\n--- Log Price Model Experiments ---")

    print(f"Completed experiments: {len(completed)}/2")
    print(f"Remaining experiments: {len(pending_models)}")

    if pending_models:

        # Load and validate the dataset
        df = load_data()

        validate_data(df)

        # Use the original dataset splits
        splits = split_data(df)

        del df
        gc.collect()

        # Prepare the comprehensive feature set
        data = prepare_model_data(
            splits,
            feature_set=FEATURE_SET
        )

        print(f"\nFeature set: {FEATURE_SET}")
        print(f"Number of features: {len(data['features'])}")
        print(f"Training observations: {len(data['y_train']):,}")
        print(f"Validation observations: {len(data['y_validation']):,}")

        # Train remaining models
        for model_config in pending_models:

            experiment_results = train_log_model(
                model_config,
                data,
                splits
            )

            results = pd.concat(
                [results, experiment_results],
                ignore_index=True
            )

            # Save results after each experiment
            results = save_results(results)

            completed.add(model_config["name"])

            print(
                f"\nCompleted experiments: "
                f"{len(completed)}/2"
            )

            print(
                f"Results saved to: "
                f"{OPTIMIZATION_RESULTS_FILE.name}"
            )

            del experiment_results
            gc.collect()

        del data
        del splits
        gc.collect()

    else:

        print("\nAll experiments have already been completed.")

    # Compare original and transformed models
    compare_results(results)

    execution_time = time.time() - start_time

    print("\n--- Experiment Summary ---")

    print(f"Completed experiments: {len(completed)}/2")

    print(
        f"Total execution time: "
        f"{execution_time / 60:.2f} minutes"
    )

    print(f"Results saved to: {OPTIMIZATION_RESULTS_FILE}")


if __name__ == "__main__":
    main()