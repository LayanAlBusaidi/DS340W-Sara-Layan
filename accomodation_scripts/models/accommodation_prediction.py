import math
import unicodedata
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from data_preparation import load_data, RESULTS_DIR
from final_accomodation_model import predict_accommodation


# 1. Define the saved model path
MODEL_PATH = RESULTS_DIR / "final_lightgbm_model.joblib"

AMENITY_FEATURES = {
    "Wi-Fi": "has_wifi",
    "Kitchen": "has_kitchen",
    "Air conditioning": "has_air_conditioning",
    "Heating": "has_heating",
    "Pool": "has_pool",
    "Parking": "has_parking",
    "Washer": "has_washer",
    "Dryer": "has_dryer",
    "TV": "has_tv",
    "Workspace": "has_workspace",
    "Gym": "has_gym",
    "Hot tub": "has_hot_tub",
    "Breakfast": "has_breakfast",
    "Elevator": "has_elevator"
}

SPENDING_PERCENTILES = {
    "Budget-friendly": 25,
    "Balanced": 50,
    "Higher-end": 75
}


# 2. Standardize city names
def normalize_city(value):

    value = unicodedata.normalize("NFKC", str(value))
    value = " ".join(value.strip().lower().split())

    city_mapping = {
        "ank": "ankara",
        "bak": "baku"
    }

    return city_mapping.get(value, value)


# 3. Load and cache accommodation data
@st.cache_resource
def load_accommodation_data():

    df = load_data()

    df["normalized_city"] = df["city"].apply(normalize_city)

    return df


# 4. Load and cache the trained model
@st.cache_resource
def load_accommodation_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "The saved accommodation model was not found."
        )

    return joblib.load(MODEL_PATH)


# 5. Retrieve supported destinations
@st.cache_data
def get_accommodation_cities():

    df = load_accommodation_data()

    return sorted(
        df["normalized_city"].dropna().unique().tolist()
    )


# 6. Retrieve available accommodation types
@st.cache_data
def get_accommodation_types(destination):

    df = load_accommodation_data()

    city = normalize_city(destination)

    matches = df[df["normalized_city"] == city]

    return sorted(
        matches["room_type"].dropna().unique().tolist()
    )


# 7. Filter properties based on user preferences
def select_listings(user_input):

    df = load_accommodation_data()

    city = normalize_city(user_input["destination"])

    accommodation_type = user_input["accommodation_type"]

    travelers = user_input["travelers"]
    rooms = user_input["rooms"]
    nights = user_input["nights"]

    minimum_bedrooms = user_input.get("minimum_bedrooms", 0)
    minimum_bathrooms = user_input.get("minimum_bathrooms", 0)
    amenities = user_input.get("amenities", [])

    if travelers < 1 or rooms < 1 or nights < 1:
        raise ValueError("Invalid trip details.")

    guests_per_unit = math.ceil(travelers / rooms)

    # Filter by destination
    matches = df[
        df["normalized_city"] == city
    ].copy()

    if matches.empty:
        raise ValueError(
            "Accommodation data is unavailable for this destination."
        )

    # Keep the most recent record for each property
    matches = matches.sort_values(
        "last_scraped",
        ascending=False
    )

    matches = matches.drop_duplicates(subset=["id"])

    # Filter by accommodation type
    if accommodation_type != "No preference":

        matches = matches[
            matches["room_type"] == accommodation_type
        ]

    # Filter by guest capacity
    matches = matches[
        matches["accommodates"] >= guests_per_unit
    ]

    # Filter by stay restrictions
    matches = matches[
        (
            matches["minimum_nights"].isna()
            | (matches["minimum_nights"] <= nights)
        )
        &
        (
            matches["maximum_nights"].isna()
            | (matches["maximum_nights"] >= nights)
        )
    ]

    # Filter by optional property preferences
    if minimum_bedrooms > 0:

        matches = matches[
            matches["bedrooms"] >= minimum_bedrooms
        ]

    if minimum_bathrooms > 0:

        matches = matches[
            matches["bathroom_count"] >= minimum_bathrooms
        ]

    # Filter by selected amenities
    for amenity in amenities:

        if amenity not in AMENITY_FEATURES:
            raise ValueError(f"Unsupported amenity: {amenity}")

        feature = AMENITY_FEATURES[amenity]

        matches = matches[matches[feature] == 1]

    if matches.empty:

        raise ValueError(
            "No accommodation properties match your preferences. "
            "Try removing some optional requirements."
        )

    total_matches = len(matches)

    # Select a representative sample
    if total_matches > 1000:

        matches = matches.sample(
            n=1000,
            random_state=42
        )

    return matches.copy(), total_matches


# 8. Update temporal features
def prepare_prediction_features(listings, user_input):

    listings = listings.copy()

    checkin = pd.Timestamp(user_input["departure_date"])

    lead_days = user_input["days_until_departure"]
    nights = user_input["nights"]

    if lead_days < 0 or nights <= 0:
        raise ValueError("Invalid travel dates.")

    listings["booking_lead_days"] = lead_days
    listings["stay_duration"] = nights

    listings["checkin_month"] = checkin.month
    listings["checkin_year"] = checkin.year
    listings["checkin_quarter"] = checkin.quarter

    listings["checkin_day_of_week"] = checkin.dayofweek

    listings["is_weekend"] = int(
        checkin.dayofweek in [4, 5]
    )

    listings["month_sin"] = np.sin(
        2 * np.pi * checkin.month / 12
    )

    listings["month_cos"] = np.cos(
        2 * np.pi * checkin.month / 12
    )

    listings["weekday_sin"] = np.sin(
        2 * np.pi * checkin.dayofweek / 7
    )

    listings["weekday_cos"] = np.cos(
        2 * np.pi * checkin.dayofweek / 7
    )

    # Assign the booking horizon
    if lead_days <= 7:
        horizon = "immediate"

    elif lead_days <= 30:
        horizon = "short_term"

    elif lead_days <= 90:
        horizon = "medium_term"

    elif lead_days <= 182:
        horizon = "long_term"

    else:
        horizon = "extended"

    listings["booking_horizon"] = horizon

    return listings


# 9. Predict accommodation expenses
def predict_accommodation_expenses(user_input):

    listings, total_matches = select_listings(user_input)

    features = prepare_prediction_features(
        listings,
        user_input
    )

    model = load_accommodation_model()

    booking_horizon = features["booking_horizon"].iloc[0]

    # Match the features used during training
    features = features[model.feature_names_in_]

    predictions = predict_accommodation(
        model,
        features
    )

    # Calculate predicted price percentiles
    p10, p25, p50, p75, p90 = np.percentile(
        predictions,
        [10, 25, 50, 75, 90]
    )

    spending_style = user_input["accommodation_spending"]

    selected_percentile = SPENDING_PERCENTILES[
        spending_style
    ]

    nightly_price = float(
        np.percentile(predictions, selected_percentile)
    )

    rooms = user_input["rooms"]
    nights = user_input["nights"]
    travelers = user_input["travelers"]

    multiplier = rooms * nights

    total = nightly_price * multiplier

    # 10. Return personalized accommodation estimates
    return {
        "nightly_per_room": round(nightly_price, 2),
        "nightly_total": round(nightly_price * rooms, 2),
        "total": round(total, 2),
        "per_person": round(total / travelers, 2),

        "nightly_lower": round(float(p25), 2),
        "nightly_upper": round(float(p75), 2),

        "lower_estimate": round(float(p25) * multiplier, 2),
        "upper_estimate": round(float(p75) * multiplier, 2),

        "affordable_estimate": round(float(p10) * multiplier, 2),
        "typical_estimate": round(float(p50) * multiplier, 2),
        "expensive_estimate": round(float(p90) * multiplier, 2),

        "matching_listings": total_matches,
        "analyzed_listings": len(listings),

        "limited_matches": len(listings) < 20,

        "accommodation_type": user_input["accommodation_type"],
        "accommodation_spending": spending_style,

        "booking_horizon": booking_horizon,
        "beyond_training_horizon":
            user_input["days_until_departure"] > 364,

        "currency": "EUR"
    }