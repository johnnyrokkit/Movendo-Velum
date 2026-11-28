FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY velum ./velum
# models/plates.onnx and models/faces.onnx are produced by scripts/convert.py and are not in the repository.
COPY models ./models
ENV BLUR_MODELS=/app/models
CMD ["sh", "-c", "uvicorn velum.app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
