# Hotel booking cancellation app
# Staff enter six booking details and get the chance that the booking is canceled.

import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Hotel Cancellation Risk")

# Load the saved model, which sits in the model folder next to this file
app_folder = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(app_folder, "model", "hotel_cancellation.joblib"))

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

st.title("Hotel Booking Cancellation Risk")
st.write("Enter the booking details below, then press the button to see how likely the booking is to be canceled.")

# The six booking details
lead_time = st.number_input("Days between booking and arrival", min_value=0, max_value=730, value=30)
segment_choice = st.selectbox("How was the booking made?", list(market_segments.keys()))
deposit_choice = st.selectbox("Deposit", list(deposit_types.keys()))
repeated_choice = st.radio("Has this guest stayed with us before?", ["No", "Yes"], horizontal=True)
previous_cancellations = st.number_input("Earlier bookings this guest canceled", min_value=0, max_value=30, value=0)
special_requests = st.number_input("Special requests (for example a high floor or a twin bed)", min_value=0, max_value=5, value=0)

if st.button("Predict"):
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
    probability = model.predict_proba(booking)[0, 1]

    st.metric("Chance of cancellation", f"{probability:.0%}")
    st.progress(float(probability))
    st.write("For comparison, about 37 out of every 100 bookings are canceled.")
