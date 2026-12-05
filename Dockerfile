FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY velum ./velum
# models/plates.onnx is not in the repository (see ATTRIBUTION.md). Built from the repository alone, the image holds no
# model and fetches it at start from VELUM_PLATES_URL, checked against VELUM_PLATES_SHA256 (velum/fetch_model.py); built
# with the file in models/, it uses that. models/faces.onnx is needed only when BLUR_FACES=true.
COPY models ./models
ENV BLUR_MODELS=/app/models
CMD ["sh", "-c", "python -m velum.fetch_model && uvicorn velum.app:app --host 0.0.0.0 --port ${PORT:-8080} --workers 1"]
