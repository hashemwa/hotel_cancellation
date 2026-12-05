# Predict page
# Staff enter six booking details and get the chance that the booking is canceled.

import os

import joblib
import pandas as pd
import streamlit as st

# About 37 out of every 100 bookings in the data were canceled
typical_rate = 0.37

# Load the saved model, which sits in the model folder one level above this file
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model = joblib.load(os.path.join(project_folder, "model", "hotel_cancellation.joblib"))

# Names shown to staff on the left, and the values the model knows on the right
market_segments = {
    "Online travel agent": "Online TA",
    "Travel agent or tour operator (not online)": "Offline TA/TO",
    "Group booking": "Groups",
    "Direct with the hotel": "Direct",
    "Corporate": "Corporate",
    "Complimentary": "Complementary",
    "Aviation": "Aviation",
}

deposit_types = {
    "No deposit": "No Deposit",
    "Non-refundable deposit": "Non Refund",
    "Refundable deposit": "Refundable",
}

# ---- Heading ----
st.title("Cancellation Risk Check")
st.caption("Enter a booking's details to see how likely it is to be canceled.")

left, right = st.columns([3, 2], gap="large")

# ---- Left side: the booking details ----
with left:
    with st.container(border=True):
        st.subheader("Booking details")

        with st.form("booking_form", border=False):
            col1, col2 = st.columns(2)

            with col1:
                lead_time = st.number_input(
                    "Days between booking and arrival",
                    min_value=0,
                    max_value=730,
                    value=30,
                    help="How many days before arrival the booking was made.",
                )
                segment_choice = st.selectbox(
                    "How was the booking made?",
                    list(market_segments.keys()),
                )
                deposit_choice = st.selectbox(
                    "Deposit",
                    list(deposit_types.keys()),
                )

            with col2:
                repeated_choice = st.radio(
                    "Has this guest stayed with us before?",
                    ["No", "Yes"],
                    horizontal=True,
                )
                previous_cancellations = st.number_input(
                    "Earlier bookings this guest canceled",
                    min_value=0,
                    max_value=30,
                    value=0,
                )
                special_requests = st.number_input(
                    "Special requests",
                    min_value=0,
                    max_value=5,
                    value=0,
                    help="For example a high floor, a twin bed, or a quiet room.",
                )

            submitted = st.form_submit_button(
                "Check cancellation risk",
                type="primary",
                icon=":material/search:",
                width="stretch",
            )

# ---- Right side: the result ----
with right:
    with st.container(border=True):
        st.subheader("Result")

        if submitted:
            # Put the answers in one row, with the same column names the model was trained on
            booking = pd.DataFrame(
                {
                    "lead_time": [lead_time],
                    "is_repeated_guest": [1 if repeated_choice == "Yes" else 0],
                    "previous_cancellations": [previous_cancellations],
                    "total_of_special_requests": [special_requests],
                    "deposit_type": [deposit_types[deposit_choice]],
                    "market_segment": [market_segments[segment_choice]],
                }
            )

            # Chance of cancellation, between 0 and 1
            probability = float(model.predict_proba(booking)[0, 1])

            # How far this booking is from a typical one, in percentage points
            difference = round((probability - typical_rate) * 100)

            if difference > 0:
                comparison = f"{difference} points above a typical booking"
            elif difference < 0:
                comparison = f"{-difference} points below a typical booking"
            else:
                comparison = "The same as a typical booking"

            st.metric("Chance of cancellation", f"{probability:.0%}")
            st.progress(probability)
            st.write(comparison)
            st.caption(
                "A typical booking has about a 37% chance of being canceled. "
                "This is an estimate based on past bookings, not a certainty."
            )
        else:
            st.info(
                "Fill in the booking details and press the button to see the result.",
                icon=":material/arrow_back:",
            )
