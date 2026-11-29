# Beyond the Booking Window: Machine Learning for Personalized Travel Budget Forecasting

**DS 340W — The Pennsylvania State University**

## Project Overview

This project develops a machine learning-based system that estimates personalized future travel budgets by combining airfare, accommodation, and daily travel expenses. Predictions are based on the user's destination, travel dates, trip duration, number of travelers, and individual preferences.

The project also explores the feasibility of forecasting travel expenses beyond conventional booking windows, including trips planned more than six months in advance.

## Data Sources and Preprocessing

### Airfare

**Sources:** https://zenodo.org/records/23850432

The airfare dataset contains historical monthly flight prices across international routes. Preprocessing involved handling missing values, standardizing city names and dates, cleaning price records, and constructing historical price sequences for time-series prediction. The cleaned dataset contains 210,528 monthly airfare records, with prices expressed in EUR.

### Accommodation

**Source:** https://insideairbnb.com/get-the-data/

Detailed Airbnb listing data was collected using an automated Python download script. Preprocessing included extracting pricing information, converting currencies to EUR, handling missing values, removing invalid records and outliers, and engineering features related to booking lead time, location, property characteristics, amenities, reviews, and availability. The final dataset contains 1,238,601 observations across 111 cities.

Historical exchange rates were obtained from https://frankfurter.dev/.

### Daily Expenses

**Source:** https://www.kaggle.com/datasets/mvieira101/global-cost-of-living

The dataset provides city-level prices for meals, beverages, transportation, and entertainment. Preprocessing included standardizing city and country names, removing duplicates, handling invalid values, and estimating missing prices using country-level medians. The cleaned dataset contains 4,839 city-country records across 214 countries.

## Modeling and Evaluation

### Airfare Prediction

Traditional machine learning and deep learning models were evaluated for future airfare prediction. A Recurrent Neural Network (RNN) was selected for the final application, using historical monthly airfare sequences to predict future flight prices.

### Accommodation Prediction

Linear Regression, Ridge, Lasso, Decision Tree, Random Forest, XGBoost, CatBoost, and LightGBM were evaluated across different feature sets and booking horizons.

A total of 63 model configurations were evaluated, including logarithmic price transformations and hyperparameter optimization. The optimized LightGBM model was selected for the final application.

### Daily Expense Estimation

Daily expenses are calculated using destination-specific prices, trip duration, number of travelers, and personalized dining, transportation, and activity preferences.

### Evaluation Metrics

Model performance was evaluated using Mean Absolute Error (MAE),
Root Mean Squared Error (RMSE), and R².

#### Flight Price Prediction

The final flight model, a Recurrent Neural Network (RNN),
achieved the following results on the evaluation dataset:

| Metric | Result |
|---|---:|
| MAE | €27.77 |
| RMSE | €39.29 |
| R² | 0.8474 |

The RNN was selected for integration into the application
and uses recursive monthly forecasting to estimate future
airfare beyond the available departure months.

#### Accommodation Price Prediction

The final accommodation model achieved the following results
on the independent test dataset:

| Metric | Overall | Extended Horizon (183+ days) |
|---|---:|---:|
| MAE | €71.60 | €96.18 |
| RMSE | €166.72 | €218.37 |
| R² | 0.6521 | 0.5356 |

## Streamlit Application

The application integrates all three expense components into an interactive travel budget estimator.

Users can customize their:

- Departure and destination cities
- Travel dates and number of travelers
- Accommodation type, number of units, and spending preferences
- Bedroom, bathroom, and amenity requirements
- Dining, transportation, and activity preferences

The application provides a total estimated travel budget, per-person costs, accommodation price ranges, detailed expense breakdowns, and an interactive donut chart.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/LayanAlBusaidi/DS340W-Sara-Layan.git
cd DS340W-Sara-Layan
```

Run all subsequent commands from the project root directory.

### 2. Install Required Libraries

```bash
python -m pip install pandas numpy scikit-learn torch lightgbm xgboost catboost joblib streamlit plotly matplotlib requests beautifulsoup4
```

### 3. Download and Prepare the Accommodation Data

Due to GitHub file size limitations, the raw and cleaned accommodation datasets are not included in the repository.

Run the following scripts in order:

```bash
python accomodation_scripts/download_airbnb.py
python accomodation_scripts/accommodation_preprocessing.py
python accomodation_scripts/accommodation_cleaning.py
```

These scripts automatically download, preprocess, and clean the accommodation data.

The final cleaned dataset should be located at:

```text
data/accommodation/clean/clean_accommodation.csv
```

### 4. Verify the Saved Models

The trained models are provided in the repository:

```text
results/recurrent_flight_models/rnn_model.pt

accomodation_scripts/results/final_lightgbm_model.joblib
```

Model retraining is not required to run the application.

### 5. Launch the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Limitations

- Predicted expenses are estimates rather than guaranteed booking prices.
- Prediction uncertainty may increase for longer booking horizons.
- Accommodation estimates are based on Airbnb listing data.
- Daily expense estimates do not account for future inflation, and entertainment costs use cinema prices as a proxy.
- Large datasets may increase application loading time.

## Team Members

- Layan Al Busaidi — lma5769
- Sara Al Riyami — ssa5596
