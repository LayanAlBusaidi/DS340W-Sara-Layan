# Required packages:
# python -m pip install pandas numpy scikit-learn

import time
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from data_preparation import (
    load_data,
    validate_data,
    split_data,
    prepare_model_data,
    create_preprocessor,
    FEATURE_SETS
)


# 1. Calculate evaluation metrics

def calculate_metrics(y_true, y_pred):

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred) if len(y_true) > 1 else np.nan
    }


# 2. Evaluate different booking horizons

def evaluate_booking_horizons(y_true, y_pred, booking_lead_days):

    evaluation_df = pd.DataFrame({
        "actual": np.asarray(y_true),
        "predicted": np.asarray(y_pred),
        "booking_lead_days": np.asarray(booking_lead_days)
    })

    # Group predictions by booking lead time
    evaluation_df["booking_horizon"] = pd.cut(
        evaluation_df["booking_lead_days"],
        bins=[-1, 7, 30, 90, 182, np.inf],
        labels=[
            "immediate",
            "short_term",
            "medium_term",
            "long_term",
            "extended"
        ]
    )

    results = []

    for horizon, group in evaluation_df.groupby(
        "booking_horizon",
        observed=True
    ):

        metrics = calculate_metrics(
            group["actual"],
            group["predicted"]
        )

        results.append({
            "booking_horizon": str(horizon),
            "observations": len(group),
            **metrics
        })

    return results


# 3. Train and evaluate a model

def train_model(
    model_name,
    estimator,
    splits,
    feature_set="comprehensive",
    scale_numeric=False,
    native_categorical=False,
    baseline=False
):

    print(f"\n--- Training {model_name} ---")

    # Prepare baseline inputs
    if baseline:

        X_train = np.zeros((len(splits["train"]), 1))
        X_validation = np.zeros((len(splits["validation"]), 1))

        y_train = splits["train"]["nightly_price_eur"]
        y_validation = splits["validation"]["nightly_price_eur"]

        features = []

        model = estimator
        feature_set = "none"

    else:

        # Prepare selected feature set
        data = prepare_model_data(
            splits,
            feature_set=feature_set
        )

        X_train = data["X_train"]
        y_train = data["y_train"]

        X_validation = data["X_validation"]
        y_validation = data["y_validation"]

        features = data["features"]
        numerical_features = data["numerical_features"]
        categorical_features = data["categorical_features"]

        # Use native categorical handling for CatBoost
        if native_categorical:

            estimator.set_params(
                cat_features=categorical_features
            )

            model = estimator

        else:

            # Create preprocessing pipeline
            preprocessor = create_preprocessor(
                numerical_features,
                categorical_features,
                scale_numeric=scale_numeric
            )

            model = Pipeline([
                ("preprocessor", preprocessor),
                ("regressor", estimator)
            ])

    # Train the model
    start_time = time.time()

    model.fit(X_train, y_train)

    training_time = time.time() - start_time

    # Predict validation prices
    start_time = time.time()

    predictions = model.predict(X_validation)

    prediction_time = time.time() - start_time

    # Prevent negative price predictions
    predictions = np.maximum(predictions, 0)

    # Calculate overall validation metrics
    metrics = calculate_metrics(
        y_validation,
        predictions
    )

    results = {
        "model": model_name,
        "feature_set": feature_set,
        "booking_horizon": "overall",
        "observations": len(y_validation),
        "number_of_features": len(features),
        **metrics,
        "training_time": training_time,
        "prediction_time": prediction_time
    }

    # Calculate metrics for each booking horizon
    horizon_results = evaluate_booking_horizons(
        y_validation,
        predictions,
        splits["validation"]["booking_lead_days"]
    )

    all_results = [results]

    for horizon_result in horizon_results:

        all_results.append({
            "model": model_name,
            "feature_set": feature_set,
            "number_of_features": len(features),
            **horizon_result
        })

    # Display model performance
    print(f"\nModel: {model_name}")
    print(f"Feature set: {feature_set}")
    print(f"MAE: {metrics['MAE']:.2f} EUR")
    print(f"RMSE: {metrics['RMSE']:.2f} EUR")
    print(f"R2: {metrics['R2']:.4f}")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.2f} seconds")

    return pd.DataFrame(all_results)


# 4. Run experiments across feature sets

def run_experiments(
    model_name,
    model_factory,
    scale_numeric=False,
    native_categorical=False,
    baseline=False,
    feature_sets=None,
    splits=None
):

    # Load and split data if needed
    if splits is None:

        df = load_data()
        validate_data(df)
        splits = split_data(df)

        del df

    # Select feature sets
    if baseline:
        feature_sets = ["none"]

    elif feature_sets is None:
        feature_sets = list(FEATURE_SETS.keys())

    results = []

    # Train a model for each feature set
    for feature_set in feature_sets:

        estimator = model_factory()

        experiment_results = train_model(
            model_name=model_name,
            estimator=estimator,
            splits=splits,
            feature_set=feature_set,
            scale_numeric=scale_numeric,
            native_categorical=native_categorical,
            baseline=baseline
        )

        results.append(experiment_results)

    # Combine experiment results
    results_df = pd.concat(
        results,
        ignore_index=True
    )

    # Display overall model results
    overall_results = results_df[
        results_df["booking_horizon"] == "overall"
    ]

    print("\n--- Experiment summary ---")

    print(
        overall_results[
            [
                "model",
                "feature_set",
                "number_of_features",
                "MAE",
                "RMSE",
                "R2",
                "training_time",
                "prediction_time"
            ]
        ].round(4).to_string(index=False)
    )

    # Display booking horizon results
    horizon_results = results_df[
        results_df["booking_horizon"] != "overall"
    ]

    print("\n--- Booking horizon results ---")

    print(
        horizon_results[
            [
                "model",
                "feature_set",
                "booking_horizon",
                "observations",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].round(4).to_string(index=False)
    )

    return results_df