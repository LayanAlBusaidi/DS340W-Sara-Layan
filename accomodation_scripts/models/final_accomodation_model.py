import numpy as np
import pandas as pd
import joblib
from data_preparation import RESULTS_DIR

from sklearn.pipeline import Pipeline

from data_preparation import (
    load_data,
    validate_data,
    split_data,
    prepare_model_data,
    create_preprocessor
)

from lightgbm_model import create_model


# 1. Create the optimized LightGBM model
def create_final_model():

    model = create_model()

    model.set_params(
        n_estimators=500,
        max_depth=12,
        num_leaves=63,
        learning_rate=0.1,
        min_child_samples=20
    )

    return model


# 2. Prepare the final training and testing datasets
def prepare_final_data():

    df = load_data()
    validate_data(df)

    splits = split_data(df)

    del df

    final_splits = {
        "train": pd.concat(
            [splits["train"], splits["validation"]],
            ignore_index=True
        ),
        "validation": splits["validation"],
        "test": splits["test"]
    }

    data = prepare_model_data(
        final_splits,
        feature_set="comprehensive"
    )

    return data


# 3. Train the final model
def train_final_model(data=None):

    if data is None:
        data = prepare_final_data()

    preprocessor = create_preprocessor(
        data["numerical_features"],
        data["categorical_features"],
        scale_numeric=False
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", create_final_model())
    ])

    print("\n--- Training Final LightGBM Model ---")
    print(f"Training observations: {len(data['X_train']):,}")
    print(f"Number of features: {len(data['features'])}")

    model.fit(
        data["X_train"],
        data["y_train"]
    )

    print("Final model training completed.")

    return model


# 4. Predict accommodation prices
def predict_accommodation(model, input_data):

    predictions = model.predict(input_data)

    predictions = np.maximum(predictions, 0)

    if not np.isfinite(predictions).all():
        raise ValueError("Invalid accommodation predictions.")

    return predictions

# 5. Save the trained model
def save_final_model():

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    model = train_final_model()

    model_path = RESULTS_DIR / "final_lightgbm_model.joblib"

    joblib.dump(model, model_path, compress=3)

    file_size = model_path.stat().st_size / (1024 ** 2)

    print("\nFinal model saved successfully.")
    print(f"Model path: {model_path}")
    print(f"Model size: {file_size:.2f} MB")

    return model_path


if __name__ == "__main__":
    save_final_model()