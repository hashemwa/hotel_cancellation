# Monitoring page
# Shows how the model performed on each month of 2017 and whether the bookings changed.
# The numbers come from the files saved by monitoring.ipynb.

import os

import altair as alt
import pandas as pd
import streamlit as st

# The monitoring folder sits one level above this views folder
project_folder = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
metrics = pd.read_csv(os.path.join(project_folder, "monitoring", "monthly_metrics.csv"))
drift = pd.read_csv(os.path.join(project_folder, "monitoring", "monthly_drift.csv"))

# A month with a ROC AUC below this limit is flagged for review
auc_limit = 0.75

# Colors for the lines in the charts
line_colors = ["#2563eb", "#f59e0b", "#10b981"]


def show_line_chart(data, y_title, y_min, y_max):
    """Draw one line for every column in data except month."""
    # Stack the columns so there is one row for each month and line
    long_data = data.melt(id_vars="month", var_name="line", value_name="value")
    line_names = [name for name in data.columns if name != "month"]

    chart = (
        alt.Chart(long_data)
        .mark_line(point=True, strokeWidth=2.5)
        .encode(
            x=alt.X("month", title="Arrival month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("value", title=y_title, scale=alt.Scale(domain=[y_min, y_max])),
            color=alt.Color(
                "line",
                title="",
                scale=alt.Scale(domain=line_names, range=line_colors[: len(line_names)]),
                legend=alt.Legend(orient="bottom"),
            ),
        )
        .properties(height=300)
    )
    st.altair_chart(chart, width="stretch")


# ---- Heading ----
st.title("Model Monitoring")
st.caption(
    "The model was trained on 2015 and 2016 bookings. "
    "Here the 2017 bookings are replayed one month at a time to check that the model still works."
)

# ---- Summary ----
latest = metrics.iloc[-1]
flagged = metrics[metrics["needs_review"]]

col1, col2, col3, col4 = st.columns(4)
col1.metric("Months monitored", len(metrics), border=True)
col2.metric("Bookings scored", f"{metrics['bookings'].sum():,}", border=True)
col3.metric("ROC AUC, latest month", f"{latest['roc_auc']:.3f}", border=True)
col4.metric("Months needing review", len(flagged), border=True)

if len(flagged) > 0:
    flagged_months = ", ".join(flagged["month"])
    st.warning(
        f"ROC AUC fell below {auc_limit} in: {flagged_months}. "
        "The model should be reviewed and retrained on newer bookings.",
        icon=":material/warning:",
    )
else:
    st.success(
        f"ROC AUC stayed above {auc_limit} in every month.",
        icon=":material/check_circle:",
    )

# ---- The three sections of the dashboard ----
performance_tab, drift_tab, table_tab = st.tabs(["Performance", "Data drift", "Monthly scores"])

with performance_tab:
    left, right = st.columns(2, gap="large")

    with left:
        with st.container(border=True):
            st.subheader("ROC AUC by month")
            st.caption("How well the model ranks bookings by risk. Higher is better.")
            auc_chart = pd.DataFrame(
                {
                    "month": metrics["month"],
                    "ROC AUC": metrics["roc_auc"],
                    "Review limit": auc_limit,
                }
            )
            show_line_chart(auc_chart, "ROC AUC", 0.5, 1.0)

    with right:
        with st.container(border=True):
            st.subheader("Real and predicted cancellation rate")
            st.caption("If the model matches the data, the two lines stay close together.")
            rate_chart = pd.DataFrame(
                {
                    "month": metrics["month"],
                    "Real": metrics["actual_cancel_rate"],
                    "Predicted": metrics["predicted_cancel_rate"],
                }
            )
            show_line_chart(rate_chart, "Cancellation rate", 0.0, 0.6)

    with st.container(border=True):
        st.subheader("Precision, recall, and F1")
        st.caption("These use a cutoff of 50% to turn the chance of cancellation into a yes or no.")
        score_chart = pd.DataFrame(
            {
                "month": metrics["month"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
            }
        )
        show_line_chart(score_chart, "Score", 0.0, 1.0)

with drift_tab:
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

    with st.container(border=True):
        st.subheader(choice)
        show_line_chart(drift_chart, choice, 0.0, highest * 1.2)

with table_tab:
    st.write("One row for each month of 2017. A ticked box in the last column means the month is flagged for review.")
    st.dataframe(metrics, hide_index=True, width="stretch")
