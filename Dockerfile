FROM python:3.14-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0"

COPY pyproject.toml ./
COPY src/ ./src/
# Keep the source layout so the HTML detector resolves /app/models.
RUN python -m pip install --no-cache-dir -e ".[text-detector,image-detector]" \
    "catboost==1.2.10" "scikit-learn==1.9.1" "transformers==5.16.1"

# Transformers' AutoImageProcessor requires Torchvision.
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torchvision==0.29.2"

COPY api.py ./
COPY static/ ./static/

USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
