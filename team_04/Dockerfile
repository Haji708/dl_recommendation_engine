# CPU-only API image: FastAPI + numpy + FAISS, no PyTorch, no training data.
# Build the artifacts first (`make serve-export`), then:
#   docker build -t team04-recommender .
#   docker run --rm -p 8000:8000 team04-recommender          # demo: http://127.0.0.1:8000
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    RECSYS_SERVING_DIR=/app/artifacts/serving RECSYS_INDEX=flat

WORKDIR /app
COPY requirements-serving.txt .
RUN pip install --no-cache-dir -r requirements-serving.txt

COPY src/__init__.py src/
COPY src/serving/__init__.py src/serving/main.py src/serving/recommender.py src/serving/index.html src/serving/
COPY artifacts/serving artifacts/serving

RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "src.serving.main:app", "--host", "0.0.0.0", "--port", "8000"]
