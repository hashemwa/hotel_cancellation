# Hotel Booking Cancellation Prediction

STT 890 MLOps project by Wahid Hashem and Aryan Sharma.

This project predicts how likely a hotel booking is to be canceled. Hotel staff enter six booking details in a web app and get the chance of cancellation as a percentage.

The data is the Hotel Booking Demand dataset (119,390 bookings, July 2015 to August 2017). The notebooks read it directly from the TidyTuesday GitHub link, so there is nothing to download.

## What is in this repo

| File | What it does |
|---|---|
| analysis.ipynb | Reads the data, cleans it, and splits it into training (2015-2016) and holdout (2017) |
| eda.ipynb | Tables and charts that explore the data |
| modeling.ipynb | Trains three models, tracks them in MLflow, registers the best one, and exports it |
| monitoring.ipynb | Replays the 2017 bookings month by month and saves the monthly scores |
| app.py | Starts the Streamlit app and sets up its two pages |
| views/predict.py | The Predict page, where staff enter a booking and get the chance of cancellation |
| views/monitoring.py | The Monitoring page, the model monitoring dashboard |
| .streamlit/config.toml | The colors and style of the app |
| model/hotel_cancellation.joblib | The exported model that the app loads |
| monitoring/ | The monthly scores that the dashboard reads |
| Dockerfile, requirements.txt | Build the app as a Docker image |

## Setup

You need Python 3.14. Install the packages:

```
pip install pandas pyarrow matplotlib scikit-learn xgboost mlflow streamlit joblib
```

## Run the notebooks

Run them in this order, each from top to bottom:

1. analysis.ipynb
2. eda.ipynb
3. modeling.ipynb
4. monitoring.ipynb

The order matters. The later notebooks read the files that the earlier ones save.

## View the results in MLflow

Run modeling.ipynb first, so the MLflow records exist on your computer. Then, in a terminal in the project folder:

```
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Open http://127.0.0.1:5000 in your browser.

- Click hotel_cancellation, then Training runs, to see the runs and their scores.
- Click Model training at the top left, then Model registry, to see the model versions and the production label.

Press Ctrl+C in the terminal to stop it.

MLflow records are stored on your own computer. They are not shared through this repo, so your version numbers may be different from ours.

## Run the app

In a terminal in the project folder:

```
streamlit run app.py
```

Open http://localhost:8501 in your browser. Press Ctrl+C in the terminal to stop it.

## Monitoring dashboard

The dashboard is the second page of the app. Click Monitoring in the bar at the top of the app, or go to http://localhost:8501/Monitoring.

It shows the model's scores for each month of 2017 and whether the bookings changed compared with the training data. To update it, run monitoring.ipynb again.

## Run the app with Docker

Docker Desktop must be open. In a terminal in the project folder:

```
docker build -t hotel-cancellation .
docker run -p 8501:8501 hotel-cancellation
```

Open http://localhost:8501 in your browser. Press Ctrl+C in the terminal to stop it.

The first build takes a few minutes.

## Deployed app

- App: https://hotel-cancellation-rswx.onrender.com
- Monitoring dashboard: https://hotel-cancellation-rswx.onrender.com/Monitoring

The app is hosted on Render's free plan, so it goes to sleep when nobody uses it. The first visit after a break can take about a minute to load.
