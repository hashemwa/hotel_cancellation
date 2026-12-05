# Start from a small Python image (same Python version the model was trained with)
FROM python:3.14-slim

# Work inside the /app folder in the container
WORKDIR /app

# Install the packages first, so this step is reused when only the app changes
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the app, its pages, its theme, the saved model, and the monitoring results
COPY app.py .
COPY views/ views/
COPY .streamlit/ .streamlit/
COPY model/ model/
COPY monitoring/ monitoring/

# Streamlit's default port
EXPOSE 8501

# Start the app. Render sets PORT itself; on a laptop it falls back to 8501.
CMD streamlit run app.py --server.port=${PORT:-8501} --server.address=0.0.0.0
