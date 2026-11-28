
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# 1. Set file paths

ROOT = Path(__file__).resolve().parents[2]

RESULTS_DIR = ROOT / "accomodation_scripts" / "results"
RESULTS_FILE = RESULTS_DIR / "all_model_results.csv"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 2. Load model results

df = pd.read_csv(RESULTS_FILE)

overall_results = df[
    df["booking_horizon"] == "overall"
].copy()

# 3. Define model names and feature sets

MODEL_NAMES = {
    "baseline": "Baseline",
    "linear_regression": "Linear Regression",
    "ridge_regression": "Ridge Regression",
    "lasso_regression": "Lasso Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
    "lightgbm": "LightGBM"
}

FEATURE_SETS = {
    "basic": 4,
    "temporal": 15,
    "comprehensive": 56
}

# 4. Prepare results for each feature set

def prepare_table(feature_set):

    table = overall_results[
        (overall_results["feature_set"] == feature_set)
        | (overall_results["model"] == "baseline")
    ].copy()

    # Keep models in a consistent order
    model_order = list(MODEL_NAMES.keys())

    table["model"] = pd.Categorical(
        table["model"],
        categories=model_order,
        ordered=True
    )

    table = table.sort_values("model").reset_index(drop=True)

    # Rename models and select evaluation metrics
    table["model"] = table["model"].map(MODEL_NAMES)

    table = table[
        [
            "model",
            "MAE",
            "RMSE",
            "R2",
            "training_time",
            "prediction_time"
        ]
    ]

    table = table.rename(columns={
        "model": "Model",
        "MAE": "MAE (EUR)",
        "RMSE": "RMSE (EUR)",
        "R2": "R²",
        "training_time": "Training (s)",
        "prediction_time": "Prediction (s)"
    })

    return table


# 5. Format table values

def format_table(table):

    formatted = table.copy()

    for column in ["MAE (EUR)", "RMSE (EUR)", "Training (s)"]:
        formatted[column] = formatted[column].map(
            lambda x: f"{x:,.2f}"
        )

    for column in ["R²", "Prediction (s)"]:
        formatted[column] = formatted[column].map(
            lambda x: f"{x:.4f}"
        )

    return formatted


# 6. Generate PNG tables

def save_table_image(table, feature_set, number_of_features):

    formatted = format_table(table)

    fig, ax = plt.subplots(figsize=(13, 4.8))

    ax.axis("off")

    ax.set_title(
        f"Model Performance - {feature_set.title()} Feature Set "
        f"({number_of_features} Features)",
        fontsize=15,
        fontweight="bold",
        pad=18
    )

    # Create the table
    image_table = ax.table(
        cellText=formatted.values,
        colLabels=formatted.columns,
        cellLoc="center",
        colLoc="center",
        colWidths=[0.23, 0.14, 0.14, 0.11, 0.19, 0.19],
        loc="center"
    )

    image_table.auto_set_font_size(False)
    image_table.set_fontsize(10)
    image_table.scale(1, 1.8)

    # Format headers and alternating rows
    for (row, col), cell in image_table.get_celld().items():

        cell.set_edgecolor("#D1D5DB")
        cell.set_linewidth(0.6)

        if row == 0:
            cell.set_facecolor("#243B53")
            cell.set_text_props(
                color="white",
                weight="bold"
            )

        elif row % 2 == 0:
            cell.set_facecolor("#F0F4F8")

        else:
            cell.set_facecolor("white")

        if col == 0 and row > 0:
            cell.set_text_props(ha="left")

    # Highlight the best evaluation metrics
    best_metrics = {
        "MAE (EUR)": table["MAE (EUR)"].idxmin(),
        "RMSE (EUR)": table["RMSE (EUR)"].idxmin(),
        "R²": table["R²"].idxmax()
    }

    for metric, row_index in best_metrics.items():

        col_index = table.columns.get_loc(metric)

        cell = image_table[row_index + 1, col_index]

        cell.set_facecolor("#DCEFE3")
        cell.set_text_props(
            weight="bold",
            color="#14532D"
        )

    # Add a note about the baseline
    fig.text(
        0.5,
        0.035,
        "Validation results. The baseline uses zero features "
        "and is repeated for comparison.",
        ha="center",
        fontsize=9,
        color="#555555"
    )

    plt.tight_layout(rect=[0, 0.07, 1, 1])

    output_file = FIGURES_DIR / f"{feature_set}_results.png"

    fig.savefig(
        output_file,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print(f"Saved: {output_file.name}")


# 7. Generate Markdown tables

def save_markdown_tables():

    sections = [
        "# Accommodation Model Comparison",
        "",
        "Initial validation results for all accommodation models.",
        "",
        "The baseline uses zero features and is repeated "
        "in each table for comparison.",
        ""
    ]

    for i, (feature_set, number_of_features) in enumerate(
        FEATURE_SETS.items(), start=1
    ):

        table = prepare_table(feature_set)
        formatted = format_table(table)

        sections.append(
            f"## Table {i}. Model Performance - "
            f"{feature_set.title()} Feature Set "
            f"({number_of_features} Features)"
        )

        sections.append("")

        sections.append(
            formatted.to_markdown(
                index=False,
                disable_numparse=True
            )
        )

        sections.append("")

    output_file = RESULTS_DIR / "model_comparison.md"

    output_file.write_text(
        "\n".join(sections),
        encoding="utf-8"
    )

    print(f"Saved: {output_file.name}")


# 8. Generate all comparison tables

def main():

    print("\n--- Generating Model Comparison Tables ---\n")

    save_markdown_tables()

    for feature_set, number_of_features in FEATURE_SETS.items():

        table = prepare_table(feature_set)

        save_table_image(
            table,
            feature_set,
            number_of_features
        )

    print("\nAll comparison tables generated successfully.")


if __name__ == "__main__":
    main()
