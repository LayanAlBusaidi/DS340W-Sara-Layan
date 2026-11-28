# Required packages:
# python -m pip install pandas numpy scikit-learn xgboost catboost lightgbm

import gc
import time
import numpy as np
import pandas as pd

from data_preparation import (
    load_data,
    validate_data,
    split_data,
    FEATURE_SETS,
    RESULTS_DIR
)

from model_training import train_model

import lasso_regression
import decision_tree
import random_forest
import xgboost_model
import catboost_model
import lightgbm_model


# 1. Set results path

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_FILE = RESULTS_DIR / "all_model_results.csv"


# 2. Include previously completed experiments

def get_previous_results():

    columns = [
        "model",
        "feature_set",
        "booking_horizon",
        "observations",
        "number_of_features",
        "MAE",
        "RMSE",
        "R2",
        "training_time",
        "prediction_time"
    ]

    # Overall results
    overall_results = [
        ["baseline", "none", "overall", 185791, 0,
         135.5172, 292.5092, -0.0656, 0.0221, 0.0011],

        ["linear_regression", "basic", "overall", 185791, 4,
         111.1841, 234.7929, 0.3134, 6.6570, 0.2124],

        ["linear_regression", "temporal", "overall", 185791, 15,
         111.0363, 234.2788, 0.3164, 16.6897, 0.4520],

        ["linear_regression", "comprehensive", "overall", 185791, 56,
         98.6051, 211.1540, 0.4447, 186.7342, 0.8560],

        ["ridge_regression", "basic", "overall", 185791, 4,
         111.1897, 234.7968, 0.3134, 3.0842, 0.1133],

        ["ridge_regression", "temporal", "overall", 185791, 15,
         111.0595, 234.2992, 0.3163, 6.3958, 0.2893],

        ["ridge_regression", "comprehensive", "overall", 185791, 56,
         98.6309, 211.3313, 0.4438, 48.6361, 0.8630]
    ]

    results = pd.DataFrame(
        overall_results,
        columns=columns
    )

    # Booking horizon information
    horizons = [
        "immediate",
        "short_term",
        "medium_term",
        "long_term",
        "extended"
    ]

    observations = [
        108303,
        42767,
        19708,
        9457,
        5556
    ]

    # Previously recorded booking horizon metrics
    horizon_metrics = {

        ("baseline", "none", 0): [
            (142.3136, 307.9086, -0.0646),
            (120.2686, 239.8274, -0.0935),
            (122.7284, 277.7448, -0.0448),
            (139.5884, 311.5945, -0.0419),
            (158.8431, 362.5451, -0.0799)
        ],

        ("linear_regression", "basic", 4): [
            (115.7808, 250.0037, 0.2982),
            (98.1261, 179.5079, 0.3874),
            (105.4163, 217.8669, 0.3571),
            (117.9727, 263.9036, 0.2527),
            (130.9976, 300.2621, 0.2593)
        ],

        ("linear_regression", "temporal", 15): [
            (116.9076, 249.4874, 0.3011),
            (96.0717, 178.7222, 0.3927),
            (101.4187, 217.3928, 0.3599),
            (117.6720, 263.9684, 0.2523),
            (134.5973, 299.9351, 0.2609)
        ],

        ("linear_regression", "comprehensive", 56): [
            (102.8235, 225.2821, 0.4301),
            (84.2040, 155.5922, 0.5397),
            (94.0481, 193.8674, 0.4910),
            (110.3252, 247.7014, 0.3416),
            (123.4439, 278.4495, 0.3630)
        ],

        ("ridge_regression", "basic", 4): [
            (115.7803, 249.9973, 0.2982),
            (98.1450, 179.5401, 0.3872),
            (105.4327, 217.8896, 0.3570),
            (117.9648, 263.9057, 0.2526),
            (131.0054, 300.2599, 0.2593)
        ],

        ("ridge_regression", "temporal", 15): [
            (116.9292, 249.4981, 0.3010),
            (96.1102, 178.7766, 0.3924),
            (101.4243, 217.4316, 0.3597),
            (117.7061, 263.9701, 0.2523),
            (134.5776, 299.9415, 0.2608)
        ],

        ("ridge_regression", "comprehensive", 56): [
            (102.8338, 225.4911, 0.4291),
            (84.2668, 155.7510, 0.5388),
            (94.2153, 194.2141, 0.4891),
            (110.1283, 247.5632, 0.3423),
            (123.3647, 278.3182, 0.3636)
        ]
    }

    horizon_results = []

    for (model, feature_set, features), metrics in horizon_metrics.items():

        for horizon, count, values in zip(
            horizons,
            observations,
            metrics
        ):

            mae, rmse, r2 = values

            horizon_results.append({
                "model": model,
                "feature_set": feature_set,
                "booking_horizon": horizon,
                "observations": count,
                "number_of_features": features,
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "training_time": np.nan,
                "prediction_time": np.nan
            })

    return pd.concat(
        [results, pd.DataFrame(horizon_results)],
        ignore_index=True
    )


# 3. Define remaining models

MODELS = [
    {
        "name": "lasso_regression",
        "factory": lasso_regression.create_model,
        "scale_numeric": True,
        "native_categorical": False
    },
    {
        "name": "decision_tree",
        "factory": decision_tree.create_model,
        "scale_numeric": False,
        "native_categorical": False
    },
    {
        "name": "random_forest",
        "factory": random_forest.create_model,
        "scale_numeric": False,
        "native_categorical": False
    },
    {
        "name": "xgboost",
        "factory": xgboost_model.create_model,
        "scale_numeric": False,
        "native_categorical": False
    },
    {
        "name": "catboost",
        "factory": catboost_model.create_model,
        "scale_numeric": False,
        "native_categorical": True
    },
    {
        "name": "lightgbm",
        "factory": lightgbm_model.create_model,
        "scale_numeric": False,
        "native_categorical": False
    }
]


# 4. Load existing results

def load_results():

    if RESULTS_FILE.exists():

        results = pd.read_csv(RESULTS_FILE)

        # Restore baseline feature set if interpreted as missing
        results["feature_set"] = results["feature_set"].fillna("none")

        print("\nExisting experiment results loaded.")

    else:

        results = get_previous_results()

        print("\nPreviously completed experiments added.")

    return results


# 5. Save combined results

def save_results(results):

    results = results.drop_duplicates(
        subset=[
            "model",
            "feature_set",
            "booking_horizon"
        ],
        keep="last"
    )

    # Update the same results file after each experiment
    temporary_file = RESULTS_FILE.with_suffix(".tmp")

    results.to_csv(
        temporary_file,
        index=False
    )

    temporary_file.replace(RESULTS_FILE)

    return results


# 6. Identify completed experiments

def get_completed_experiments(results):

    overall_results = results[
        results["booking_horizon"] == "overall"
    ]

    return set(
        zip(
            overall_results["model"],
            overall_results["feature_set"]
        )
    )


# 7. Train remaining models

def train_remaining_models():

    results = load_results()

    completed = get_completed_experiments(results)

    total_experiments = 1 + 8 * len(FEATURE_SETS)

    print("\n--- Experiment progress ---")
    print(f"Completed: {len(completed)}/{total_experiments}")

    pending = [
        (model, feature_set)
        for model in MODELS
        for feature_set in FEATURE_SETS
        if (model["name"], feature_set) not in completed
    ]

    # Avoid loading data if all experiments are complete
    if not pending:

        print("\nAll experiments are already complete.")

        return results

    # Load and split data once
    df = load_data()

    validate_data(df)

    splits = split_data(df)

    del df
    gc.collect()

    # Train each remaining experiment
    for model, feature_set in pending:

        model_name = model["name"]

        print("\n" + "=" * 60)
        print(f"Model: {model_name}")
        print(f"Feature set: {feature_set}")
        print(f"Experiment: {len(completed) + 1}/{total_experiments}")
        print("=" * 60)

        estimator = model["factory"]()

        experiment_results = train_model(
            model_name=model_name,
            estimator=estimator,
            splits=splits,
            feature_set=feature_set,
            scale_numeric=model["scale_numeric"],
            native_categorical=model["native_categorical"]
        )

        # Combine new and previous results
        results = pd.concat(
            [results, experiment_results],
            ignore_index=True
        )

        # Save completed experiment
        results = save_results(results)

        completed.add(
            (model_name, feature_set)
        )

        print(f"\nCompleted: {len(completed)}/{total_experiments}")
        print("Combined results updated.")

        # Release unused memory
        del estimator
        del experiment_results

        gc.collect()

    return results


# 8. Compare overall model performance

def compare_overall_results(results):

    overall_results = results[
        results["booking_horizon"] == "overall"
    ].copy()

    # Calculate improvement compared with baseline
    baseline_mae = overall_results.loc[
        overall_results["model"] == "baseline",
        "MAE"
    ].iloc[0]

    overall_results["MAE_improvement_pct"] = (
        (baseline_mae - overall_results["MAE"])
        / baseline_mae
    ) * 100

    overall_results = overall_results.sort_values(
        by="MAE",
        ascending=True
    )

    print("\n--- Overall model comparison ---")

    print(
        overall_results[
            [
                "model",
                "feature_set",
                "number_of_features",
                "MAE",
                "RMSE",
                "R2",
                "MAE_improvement_pct",
                "training_time",
                "prediction_time"
            ]
        ].round(4).to_string(index=False)
    )

    # Identify best performing experiment
    best_model = overall_results.iloc[0]

    print("\n--- Best overall model ---")
    print(f"Model: {best_model['model']}")
    print(f"Feature set: {best_model['feature_set']}")
    print(f"MAE: {best_model['MAE']:.2f} EUR")
    print(f"RMSE: {best_model['RMSE']:.2f} EUR")
    print(f"R2: {best_model['R2']:.4f}")
    print(
        f"MAE improvement: "
        f"{best_model['MAE_improvement_pct']:.2f}%"
    )


# 9. Compare feature sets

def compare_feature_sets(results):

    overall_results = results[
        (results["booking_horizon"] == "overall")
        & (results["model"] != "baseline")
    ]

    feature_comparison = overall_results.pivot(
        index="model",
        columns="feature_set",
        values="MAE"
    )

    feature_comparison = feature_comparison.reindex(
        columns=list(FEATURE_SETS.keys())
    )

    print("\n--- Feature set comparison (MAE in EUR) ---")

    print(
        feature_comparison.round(4).to_string()
    )


# 10. Compare booking horizons

def compare_booking_horizons(results):

    horizon_results = results[
        results["booking_horizon"] != "overall"
    ]

    horizon_comparison = horizon_results.pivot(
        index=["model", "feature_set"],
        columns="booking_horizon",
        values="MAE"
    )

    horizon_comparison = horizon_comparison.reindex(
        columns=[
            "immediate",
            "short_term",
            "medium_term",
            "long_term",
            "extended"
        ]
    )

    print("\n--- Booking horizon comparison (MAE in EUR) ---")

    print(
        horizon_comparison.round(4).to_string()
    )


# 11. Compare extended booking horizon

def compare_extended_horizon(results):

    extended_results = results[
        results["booking_horizon"] == "extended"
    ].copy()

    extended_results = extended_results.sort_values(
        by="MAE",
        ascending=True
    )

    print("\n--- Extended booking horizon comparison ---")

    print(
        extended_results[
            [
                "model",
                "feature_set",
                "observations",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].round(4).to_string(index=False)
    )

    best_model = extended_results.iloc[0]

    print("\n--- Best extended horizon model ---")
    print(f"Model: {best_model['model']}")
    print(f"Feature set: {best_model['feature_set']}")
    print(f"MAE: {best_model['MAE']:.2f} EUR")
    print(f"RMSE: {best_model['RMSE']:.2f} EUR")
    print(f"R2: {best_model['R2']:.4f}")


# 12. Run model training and comparison

def main():

    start_time = time.time()

    results = train_remaining_models()

    results = save_results(results)

    compare_overall_results(results)

    compare_feature_sets(results)

    compare_booking_horizons(results)

    compare_extended_horizon(results)

    completed = get_completed_experiments(results)

    total_time = time.time() - start_time

    print("\n--- Final experiment summary ---")
    print(f"Completed experiments: {len(completed)}")
    print(f"Total result rows: {len(results)}")
    print(f"Current execution time: {total_time / 60:.2f} minutes")
    print(f"Results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()