# Two images from one file:
#   service  answers requests: models are trained offline, copied in and loaded at start-up (the default)
#   retrain  the same plus MLflow and the event log: monthly retraining and the MLflow server
FROM python:3.13-slim AS base

# LightGBM needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-service.txt .
RUN pip install --no-cache-dir -r requirements-service.txt

COPY src/ src/
COPY models/ models/
COPY reports/metrics/ reports/metrics/
ENV PYTHONPATH=/app/src


FROM base AS retrain
COPY requirements-mlops.txt .
RUN pip install --no-cache-dir -r requirements-mlops.txt
COPY data/ data/
CMD ["python", "-m", "sla.retrain", "--monthly"]


FROM base AS service
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "sla.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
