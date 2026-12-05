# Full container for the Echpochmak AI Streamlit app.
# Build:  docker build -t echpochmak-ai .
# Run:    docker run -p 8501:8501 echpochmak-ai   ->  http://localhost:8501
FROM python:3.12-slim

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install the exact locked versions first, so this layer is cached between code changes
COPY requirements.lock .
RUN pip install --no-cache-dir -r requirements.lock

# Code, data, trained model and app assets
COPY . .

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["streamlit", "run", "Home.py", "--server.port=8501", "--server.address=0.0.0.0"]
