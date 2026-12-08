# Serves the demo model in demo_model/. Python version must match the one that trained it
# (check with `python --version` in your venv; change below if it differs).
ARG PYTHON_VERSION=3.14
FROM python:${PYTHON_VERSION}-slim
WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 SOC_MODEL_PATH=/app/demo_model/triage.joblib
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt \
    && useradd --create-home appuser
COPY src ./src
COPY demo_model ./demo_model
COPY examples ./examples
USER appuser
EXPOSE 8000
# Render (and similar hosts) provide $PORT; default to 8000 locally.
CMD ["sh", "-c", "uvicorn soc_triage.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
