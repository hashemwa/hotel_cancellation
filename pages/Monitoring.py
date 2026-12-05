# Model monitoring dashboard
# Shows how the model performed on each month of 2017 and whether the bookings changed.
# The numbers come from the files saved by monitoring.ipynb.

import os

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Model Monitoring")

# The monitoring folder sits one level above this pages folder
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
metrics = pd.read_csv(os.path.join(project_folder, "monitoring", "monthly_metrics.csv"))
drift = pd.read_csv(os.path.join(project_folder, "monitoring", "monthly_drift.csv"))

# A month with a ROC AUC below this limit is flagged for review
auc_limit = 0.75


def show_line_chart(data, y_title, y_min, y_max):
    """Draw one line for every column in data except month."""
    # Stack the columns so there is one row for each month and line
    long_data = data.melt(id_vars="month", var_name="line", value_name="value")

    chart = (
        alt.Chart(long_data)
        .mark_line(point=True)
        .encode(
            x=alt.X("month", title="Arrival month"),
            y=alt.Y("value", title=y_title, scale=alt.Scale(domain=[y_min, y_max])),
            color=alt.Color("line", title=""),
        )
    )
    st.altair_chart(chart, width="stretch")


st.title("Model Monitoring Dashboard")
st.write(
    "The model was trained on 2015 and 2016 bookings. "
    "Here the 2017 bookings are replayed one month at a time to check that the model still works."
)

# ---- Summary ----
latest = metrics.iloc[-1]
flagged = metrics[metrics["needs_review"]]

col1, col2, col3 = st.columns(3)
col1.metric("Months monitored", len(metrics))
col2.metric("ROC AUC, latest month", f"{latest['roc_auc']:.3f}")
col3.metric("Months needing review", len(flagged))

if len(flagged) > 0:
    flagged_months = ", ".join(flagged["month"])
    st.warning(
        f"ROC AUC fell below {auc_limit} in: {flagged_months}. "
        "The model should be reviewed and retrained on newer bookings."
    )
else:
    st.success(f"ROC AUC stayed above {auc_limit} in every month.")

# ---- Performance ----
st.header("Performance over time")

st.subheader("ROC AUC by month")
st.write(
    "ROC AUC measures how well the model ranks bookings by risk. Higher is better. "
    "A month below the review limit is flagged."
)
auc_chart = pd.DataFrame(
    {
        "month": metrics["month"],
        "ROC AUC": metrics["roc_auc"],
        "Review limit": auc_limit,
    }
)
show_line_chart(auc_chart, "ROC AUC", 0.5, 1.0)

st.subheader("Real and predicted cancellation rate")
st.write("If the model is well matched to the data, the two lines stay close together.")
rate_chart = pd.DataFrame(
    {
        "month": metrics["month"],
        "Real cancellation rate": metrics["actual_cancel_rate"],
        "Predicted cancellation rate": metrics["predicted_cancel_rate"],
    }
)
show_line_chart(rate_chart, "Cancellation rate", 0.0, 0.6)

st.subheader("Precision, recall, and F1")
st.write("These use a cutoff of 50% to turn the chance of cancellation into a yes or no.")
score_chart = pd.DataFrame(
    {
        "month": metrics["month"],
        "Precision": metrics["precision"],
        "Recall": metrics["recall"],
        "F1": metrics["f1"],
    }
)
show_line_chart(score_chart, "Score", 0.0, 1.0)

st.subheader("Monthly scores")
st.dataframe(metrics, hide_index=True)

# ---- Data drift ----
st.header("Data drift")
st.write(
    "Data drift means new bookings look different from the bookings the model learned from. "
    "Pick an input to compare each month of 2017 with the training data."
)

# Names shown in the menu on the left, and the column names in the file on the right
drift_inputs = {
    "Share of non-refundable deposits": "share_non_refund_deposit",
    "Share of group bookings": "share_group_bookings",
    "Share of online travel agent bookings": "share_online_travel_agent",
    "Share of repeat guests": "share_repeated_guests",
    "Average days between booking and arrival": "average_lead_time",
    "Average number of special requests": "average_special_requests",
    "Average number of earlier cancellations": "average_previous_cancellations",
}

choice = st.selectbox("Input to check", list(drift_inputs.keys()))
column = drift_inputs[choice]

# The training row is the baseline; the other rows are the 2017 months
training_value = drift.loc[drift["month"] == "Training", column].iloc[0]
months_2017 = drift[drift["month"] != "Training"]

drift_chart = pd.DataFrame(
    {
        "month": months_2017["month"],
        "2017 bookings": months_2017[column],
        "Training data": training_value,
    }
)

# Start the axis at zero and leave some room above the highest value
highest = max(months_2017[column].max(), training_value)
show_line_chart(drift_chart, choice, 0.0, highest * 1.2)
