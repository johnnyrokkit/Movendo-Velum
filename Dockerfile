FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY velum ./velum
# models/plates.onnx is produced by scripts/convert.py and is not in the repository. models/faces.onnx is needed
# only when BLUR_FACES=true; the image builds and runs without it.
COPY models ./models
ENV BLUR_MODELS=/app/models
CMD ["sh", "-c", "uvicorn velum.app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
