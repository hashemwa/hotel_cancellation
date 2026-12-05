# Hotel booking cancellation app
# This file sets up the app and its two pages. The pages are in the views folder.

import streamlit as st

st.set_page_config(
    page_title="Hotel Cancellation Risk",
    page_icon=":material/hotel:",
    layout="wide",
)

# The two pages of the app
predict_page = st.Page(
    "views/predict.py",
    title="Predict",
    icon=":material/insights:",
    default=True,
)
monitoring_page = st.Page(
    "views/monitoring.py",
    title="Monitoring",
    icon=":material/monitoring:",
    url_path="Monitoring",
)

# Show the pages as a menu bar at the top, then run the page the user picked
page = st.navigation([predict_page, monitoring_page], position="top")
page.run()
