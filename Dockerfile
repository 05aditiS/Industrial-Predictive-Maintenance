# Industrial Predictive Maintenance Platform - API, dashboard and training image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg

WORKDIR /app

# libgomp1 is required by XGBoost's OpenMP runtime on slim images.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install dependencies first so this layer is cached between code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Application code, configuration, knowledge base and small model metadata.
# Trained model binaries (*.joblib) and data are mounted at runtime (see docker-compose.yml).
COPY configs/ configs/
COPY src/ src/
COPY docs/knowledge_base/ docs/knowledge_base/
COPY models/*.json models/

# Run as a non-root user.
RUN useradd --create-home --uid 1000 appuser \
    && mkdir -p data docs/figures \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
