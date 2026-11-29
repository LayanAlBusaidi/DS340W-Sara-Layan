
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from datetime import date, timedelta

# Page configuration
st.set_page_config(
    page_title="Travel Budget Predictor",
    page_icon="✈️",
    layout="wide"
)

from prediction import (
    predict_airfare,
    get_eligible_routes,
    predict_daily_expenses,
    get_destination_countries,
    get_accommodation_cities,
    get_accommodation_types,
    predict_travel_budget,
    normalize_city,
    AMENITY_FEATURES,
    DINING_PROFILES,
    TRANSPORT_PROFILES,
    ACTIVITY_PROFILES
)


# 1. Load available routes

@st.cache_data
def load_supported_routes():

    flights = get_eligible_routes()

    destinations = flights[
        "destination_city"
    ].unique()

    accommodation_cities = set(
        get_accommodation_cities()
    )

    supported_destinations = [
        city for city in destinations
        if get_destination_countries(city)
        and normalize_city(city) in accommodation_cities
    ]

    flights = flights[
        flights["destination_city"].isin(
            supported_destinations
        )
    ]

    return flights


flights = load_supported_routes()

departure_cities = sorted(
    flights["origin_city"].unique().tolist()
)


# 2. Website styling

st.markdown("""
<style>
    .block-container {
        max-width: 1100px;
        padding-top: 2rem;
    }

    .hero {
        background: linear-gradient(
            120deg, #103E46, #147D80
        );
        padding: 40px;
        border-radius: 18px;
        color: white;
        margin-bottom: 30px;
    }

    .hero h1 {
        color: white;
        font-size: 38px;
    }

    .hero p {
        font-size: 17px;
        color: #D5E8E8;
    }

    div.stFormSubmitButton > button {
        background-color: #147D80;
        color: white;
        border-radius: 10px;
        min-height: 45px;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(
            20, 125, 128, 0.08
        );
        padding: 20px;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)


# 3. Website header

st.markdown("""
<div class="hero">
    <p>SMARTER TRAVEL PLANNING</p>
    <h1>Your next adventure starts here.</h1>
    <p>Predict future travel expenses and plan
    your personalized travel budget before
    you book.</p>
</div>
""", unsafe_allow_html=True)

st.header("Plan your trip")

st.write(
    "Enter your travel details below to "
    "estimate your future travel budget."
)


# 4. Destination selection

st.subheader("📍 Destination")

col1, col2 = st.columns(2)

with col1:

    origin = st.selectbox(
        "Departure city",
        options=departure_cities,
        index=None,
        placeholder="Select departure city"
    )

if origin is not None:

    arrival_cities = sorted(
        flights.loc[
            flights["origin_city"] == origin,
            "destination_city"
        ].unique().tolist()
    )

else:

    arrival_cities = []

with col2:

    destination = st.selectbox(
        "Arrival city",
        options=arrival_cities,
        index=None,
        placeholder="Select arrival city",
        disabled=origin is None,
        key=f"destination_{origin}"
    )

# Destination country matching
destination_country = None

if destination is not None:

    countries = get_destination_countries(
        destination
    )

    if len(countries) == 1:

        destination_country = countries[0]

        st.caption(
            f"Daily expense location: "
            f"{destination}, "
            f"{destination_country.title()}"
        )

    elif len(countries) > 1:

        destination_country = st.selectbox(
            "Destination country",
            options=countries,
            index=None,
            format_func=lambda x: x.title(),
            placeholder="Select destination country",
            key=f"country_{destination}"
        )

        st.caption(
            "Country selection determines local "
            "expense prices. Airfare and accommodation "
            "country matching has not yet been verified."
        )

st.divider()


# 5. Load available accommodation types

accommodation_types = ["No preference"]

if destination is not None:

    accommodation_types += [
        room_type
        for room_type in get_accommodation_types(destination)
        if room_type not in ["Unknown", "No preference"]
    ]


# 6. User input form

with st.form("travel_form"):

    st.subheader("📅 Travel dates")

    col3, col4 = st.columns(2)

    with col3:

        departure_date = st.date_input(
            "Departure date",
            value=date.today() + timedelta(days=30),
            min_value=date.today(),
            max_value=date.today() + timedelta(days=730)
        )

    with col4:

        return_date = st.date_input(
            "Return date",
            value=date.today() + timedelta(days=37),
            min_value=date.today(),
            max_value=date.today() + timedelta(days=730)
        )

    st.divider()

    st.subheader("👥 Travelers and accommodation units")

    col5, col6 = st.columns(2)

    with col5:

        travelers = st.number_input(
            "Number of travelers",
            min_value=1,
            max_value=20,
            value=1,
            step=1
        )

    with col6:

        rooms = st.number_input(
            "Number of accommodation units",
            min_value=1,
            max_value=20,
            value=1,
            step=1
        )

    st.caption(
        "Accommodation units refer to separately rented "
        "properties or rooms, not individual bedrooms."
    )

    st.divider()


    # Accommodation preferences

    st.subheader("🏠 Accommodation preferences")

    accommodation_type = st.selectbox(
        "Accommodation type",
        options=accommodation_types,
        key=f"accommodation_type_{destination}"
    )

    accommodation_spending = st.radio(
        "Accommodation spending preference",
        ["Budget-friendly", "Balanced", "Higher-end"],
        index=1,
        horizontal=True
    )

    st.caption(
        "Choose your preferred price level among "
        "properties matching your requirements."
    )

    with st.expander("Additional accommodation preferences"):

        bedroom_col, bathroom_col = st.columns(2)

        with bedroom_col:

            minimum_bedrooms = st.number_input(
                "Minimum bedrooms per unit",
                min_value=0,
                max_value=20,
                value=0,
                step=1
            )

        with bathroom_col:

            minimum_bathrooms = st.number_input(
                "Minimum bathrooms per unit",
                min_value=0.0,
                max_value=20.0,
                value=0.0,
                step=0.5
            )

        st.caption(
            "Leave at zero if you have no preference."
        )

        amenities = st.multiselect(
            "Preferred amenities",
            options=list(AMENITY_FEATURES.keys()),
            placeholder="Select any required amenities"
        )

    st.divider()


    # Spending preferences

    st.subheader("💳 Spending preferences")

    dining_preference = st.radio(
        "Where do you prefer to eat?",
        options=list(DINING_PROFILES.keys()),
        index=1
    )

    transport_preference = st.radio(
        "How do you prefer to get around?",
        options=list(TRANSPORT_PROFILES.keys()),
        index=1
    )

    activity_preference = st.radio(
        "What kind of activities do you prefer?",
        options=list(ACTIVITY_PROFILES.keys()),
        index=1
    )

    submitted = st.form_submit_button(
        "Predict my travel budget",
        use_container_width=True
    )


# 7. Validate user input

if submitted:

    if origin is None or destination is None:

        st.error(
            "Please select departure and arrival cities."
        )

    elif destination_country is None:

        st.error(
            "Please select the destination country."
        )

    elif return_date <= departure_date:

        st.error(
            "Return date must be after departure date."
        )

    elif rooms > travelers:

        st.error(
            "Number of accommodation units "
            "cannot exceed travelers."
        )

    else:

        nights = (return_date - departure_date).days

        trip_days = nights + 1

        days_until_departure = (
            departure_date - date.today()
        ).days

        user_input = {
            "origin": origin,
            "destination": destination,
            "destination_country": destination_country,
            "departure_date": departure_date,
            "return_date": return_date,
            "departure_month": departure_date.strftime("%Y-%m"),
            "return_month": return_date.strftime("%Y-%m"),
            "travelers": travelers,
            "rooms": rooms,
            "nights": nights,
            "trip_days": trip_days,
            "days_until_departure": days_until_departure,
            "accommodation_type": accommodation_type,
            "accommodation_spending": accommodation_spending,
            "minimum_bedrooms": minimum_bedrooms,
            "minimum_bathrooms": minimum_bathrooms,
            "amenities": amenities,
            "dining_preference": dining_preference,
            "transport_preference": transport_preference,
            "activity_preference": activity_preference
        }

        st.session_state["user_input"] = user_input

        try:

            # 8. Generate estimates

            with st.spinner(
                "Predicting your travel expenses..."
            ):

                budget = predict_travel_budget(user_input)

                airfare = budget["airfare"]

                accommodation = budget["accommodation"]

                daily = budget["daily_expenses"]


            # 9. Results overview

            st.divider()

            st.header("Your travel budget estimate")

            st.subheader(
                f"{origin} → {destination}, "
                f"{destination_country.title()}"
            )

            st.caption(
                f"{departure_date.strftime('%d %b %Y')} "
                f"– {return_date.strftime('%d %b %Y')}"
            )

            col7, col8, col9, col10 = st.columns(4)

            col7.metric(
                "Trip duration",
                f"{nights} nights"
            )

            col8.metric(
                "Travelers",
                travelers
            )

            col9.metric(
                "Days until departure",
                days_until_departure
            )

            col10.metric(
                "Accommodation units",
                rooms
            )

            st.divider()

            st.metric(
                "Estimated total budget",
                f"€{budget['total']:,.2f}"
            )

            st.caption(
                "Includes airfare, accommodation "
                "and other expenses."
            )

            st.metric(
                "Estimated cost / person",
                f"€{budget['per_person']:,.2f}"
            )

            st.info(
                f"Typical budget range: "
                f"€{budget['lower_estimate']:,.2f} – "
                f"€{budget['upper_estimate']:,.2f}"
            )

            st.caption(
                "The range reflects variation in accommodation "
                "prices while holding other expenses constant."
            )

            col11, col12, col13 = st.columns(3)

            col11.metric(
                "Airfare",
                f"€{airfare['total']:,.2f}"
            )

            col12.metric(
                "Accommodation",
                f"€{accommodation['total']:,.2f}"
            )

            col13.metric(
                "Other expenses",
                f"€{daily['total']:,.2f}"
            )


            # 10. Airfare breakdown

            st.divider()

            st.subheader("✈️ Estimated airfare")

            col14, col15, col16 = st.columns(3)

            col14.metric(
                "Outbound / person",
                f"€{airfare['outbound']:,.2f}"
            )

            col15.metric(
                "Return / person",
                f"€{airfare['return']:,.2f}"
            )

            col16.metric(
                "Round trip / person",
                f"€{airfare['per_person']:,.2f}"
            )

            st.caption(
                "Predicted using our trained "
                "Recurrent Neural Network (RNN)."
            )


            # 11. Accommodation breakdown

            st.divider()

            st.subheader("🏠 Estimated accommodation")

            nightly_col, total_nightly_col, stay_col = st.columns(3)

            nightly_col.metric(
                "Nightly price / unit",
                f"€{accommodation['nightly_per_room']:,.2f}"
            )

            total_nightly_col.metric(
                "Total nightly cost",
                f"€{accommodation['nightly_total']:,.2f}"
            )

            stay_col.metric(
                "Total accommodation cost",
                f"€{accommodation['total']:,.2f}"
            )

            st.write(
                f"**Typical nightly price range per unit:** "
                f"€{accommodation['nightly_lower']:,.2f} – "
                f"€{accommodation['nightly_upper']:,.2f}"
            )

            st.markdown("#### Accommodation price estimates")

            accommodation_df = pd.DataFrame({
                "Price level": [
                    "Very affordable",
                    "Typical",
                    "More expensive"
                ],

                "Estimated stay cost (€)": [
                    accommodation["affordable_estimate"],
                    accommodation["typical_estimate"],
                    accommodation["expensive_estimate"]
                ]
            })

            st.dataframe(
                accommodation_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Estimated stay cost (€)":
                        st.column_config.NumberColumn(
                            format="€%.2f"
                        )
                }
            )

            st.caption(
                f"{accommodation['matching_listings']:,} "
                f"historical properties matched your preferences. "
                f"{accommodation['analyzed_listings']:,} "
                f"were analyzed using our LightGBM model."
            )

            if accommodation["limited_matches"]:

                st.warning(
                    "Few historical properties match your "
                    "preferences. Estimates may be less "
                    "representative."
                )

            if accommodation["beyond_training_horizon"]:

                st.warning(
                    "Your booking horizon exceeds the longest "
                    "booking lead time observed in our "
                    "accommodation dataset."
                )


            # 12. Other expenses breakdown

            st.divider()

            st.subheader("💳 Estimated other expenses")

            col17, col18, col19 = st.columns(3)

            col17.metric(
                "Total other expenses",
                f"€{daily['total']:,.2f}"
            )

            col18.metric(
                "Daily cost / person",
                f"€{daily['daily_per_person']:,.2f}"
            )

            col19.metric(
                "Trip cost / person",
                f"€{daily['total_per_person']:,.2f}"
            )

            st.markdown("#### Detailed expense breakdown")

            expenses = [
                ("🍽️ Food and dining", daily["food"]),
                ("☕ Drinks and refreshments", daily["drinks"]),
                ("🚌 Public transportation", daily["transport"]),
                ("🚕 Taxi expenses", daily["taxi"]),
                ("🎟️ Entertainment", daily["entertainment"])
            ]

            expense_table = []

            for category, amount in expenses:

                expense_table.append({
                    "Expense category": category,
                    "Daily per person (€)": round(
                        amount / (trip_days * travelers), 2
                    ),
                    "Total trip cost (€)": round(amount, 2)
                })

            expense_df = pd.DataFrame(expense_table)

            st.dataframe(
                expense_df,
                hide_index=True,
                use_container_width=True,
                column_config={
                    "Daily per person (€)":
                        st.column_config.NumberColumn(
                            format="€%.2f"
                        ),
                    "Total trip cost (€)":
                        st.column_config.NumberColumn(
                            format="€%.2f"
                        )
                }
            )

            st.caption(
                "Estimated using destination-specific "
                "prices and spending profiles."
            )


            # 13. Expense visualization

            st.divider()

            st.subheader("📊 Travel expense distribution")

            chart_data = pd.DataFrame({
                "Category": [
                    "Airfare",
                    "Accommodation",
                    "Food",
                    "Drinks",
                    "Public transport",
                    "Taxi",
                    "Entertainment"
                ],
                "Cost (€)": [
                    airfare["total"],
                    accommodation["total"],
                    daily["food"],
                    daily["drinks"],
                    daily["transport"],
                    daily["taxi"],
                    daily["entertainment"]
                ]
            })

            colors = [
                "#103E46",
                "#147D80",
                "#52A7A3",
                "#8CC9C5",
                "#D6B36A",
                "#E5CFA0",
                "#8299AD"
            ]

            figure = go.Figure(
                data=[
                    go.Pie(
                        labels=chart_data["Category"],
                        values=chart_data["Cost (€)"],
                        hole=0.68,
                        marker=dict(colors=colors),
                        textinfo="percent",
                        sort=False,
                        hovertemplate=(
                            "%{label}<br>"
                            "€%{value:,.2f}<br>"
                            "%{percent}"
                            "<extra></extra>"
                        )
                    )
                ]
            )

            figure.update_layout(
                annotations=[
                    dict(
                        text=(
                            f"<b>€{budget['total']:,.2f}</b>"
                            "<br>Total budget"
                        ),
                        x=0.5,
                        y=0.5,
                        font=dict(size=23),
                        showarrow=False
                    )
                ],
                legend=dict(
                    orientation="h",
                    y=-0.1,
                    x=0.5,
                    xanchor="center"
                ),
                margin=dict(
                    t=20,
                    b=30,
                    l=20,
                    r=20
                ),
                height=450
            )

            st.plotly_chart(
                figure,
                use_container_width=True
            )


            # 14. Estimation limitations

            with st.expander("How are expenses estimated?"):

                st.write(
                    "Airfare is predicted using a trained "
                    "Recurrent Neural Network and historical "
                    "monthly airfare sequences."
                )

                st.write(
                    "Accommodation is estimated using an "
                    "optimized LightGBM model based on travel "
                    "dates and property preferences."
                )

                st.write(
                    "Other expenses are calculated using "
                    "destination-specific item prices, "
                    "trip duration, number of travelers "
                    "and individual dining, transportation "
                    "and activity preferences."
                )

                st.write(
                    "Some missing local prices are estimated "
                    "using country-level median prices."
                )

                st.write(
                    "Daily expense estimates do not currently "
                    "account for future inflation. "
                    "Entertainment is estimated using cinema "
                    "prices as a proxy."
                )

                st.write(
                    "All results are estimates, not guaranteed "
                    "booking prices. Forecast uncertainty "
                    "may increase for longer travel horizons."
                )

        except Exception as error:

            st.error(
                f"Unable to generate prediction: {error}"
            )


# 15. Footer

st.divider()

st.caption(
    "ML-Based Personalized Travel Budget Prediction "
    "| DS 340W | Penn State"
)
