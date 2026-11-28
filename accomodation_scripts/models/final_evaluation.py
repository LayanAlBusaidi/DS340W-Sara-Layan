import time
import pandas as pd

from data_preparation import RESULTS_DIR

from final_accomodation_model import (
    prepare_final_data,
    train_final_model,
    predict_accommodation
)

from model_training import (
    calculate_metrics,
    evaluate_booking_horizons
)


RESULTS_FILE = RESULTS_DIR / "final_test_results.csv"


def main():

    # 1. Prepare the final datasets
    data = prepare_final_data()

    X_test = data["X_test"]
    y_test = data["y_test"]

    print("\n--- Final Dataset Split ---")
    print(f"Training observations: {len(data['X_train']):,}")
    print(f"Testing observations: {len(X_test):,}")
    print(f"Number of features: {len(data['features'])}")


    # 2. Train the selected LightGBM model
    start_time = time.time()

    model = train_final_model(data)

    training_time = time.time() - start_time


    # 3. Predict prices on the test dataset
    start_time = time.time()

    predictions = predict_accommodation(
        model,
        X_test
    )

    prediction_time = time.time() - start_time


    # 4. Calculate overall test metrics
    metrics = calculate_metrics(
        y_test,
        predictions
    )

    overall_results = {
        "model": "lightgbm",
        "experiment": "LGB_22",
        "dataset": "test",
        "feature_set": "comprehensive",
        "booking_horizon": "overall",
        "observations": len(y_test),
        "number_of_features": len(data["features"]),
        **metrics,
        "training_time": training_time,
        "prediction_time": prediction_time
    }

    all_results = [overall_results]


    # 5. Evaluate individual booking horizons
    horizon_results = evaluate_booking_horizons(
        y_test,
        predictions,
        X_test["booking_lead_days"]
    )

    for result in horizon_results:

        all_results.append({
            "model": "lightgbm",
            "experiment": "LGB_22",
            "dataset": "test",
            "feature_set": "comprehensive",
            "number_of_features": len(data["features"]),
            **result
        })


    # 6. Save the final test results
    results_df = pd.DataFrame(all_results)

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(
        RESULTS_FILE,
        index=False
    )


    # 7. Display the final evaluation results
    print("\n--- Final Test Results ---")

    print(
        results_df[
            [
                "booking_horizon",
                "observations",
                "MAE",
                "RMSE",
                "R2"
            ]
        ].round(4).to_string(index=False)
    )

    print("\n--- Execution Summary ---")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Prediction time: {prediction_time:.2f} seconds")

    print(f"\nResults saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()