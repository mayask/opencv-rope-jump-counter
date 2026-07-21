# ---- Stage 1: export the pinned pose model (heavy torch/ultralytics deps) ----
FROM python:3.11-slim-bookworm AS model-builder

WORKDIR /build

# Export toolchain is pinned so the baked model matches the known-good setup.
COPY requirements-export.txt .
RUN pip install --no-cache-dir -r requirements-export.txt

COPY scripts/ ./scripts/
# Produces /build/yolov8n-pose-416x640.onnx (verifies source checkpoint sha256).
RUN python scripts/export_model.py

# ---- Stage 2: lean runtime image ----
FROM python:3.11-slim-bookworm

# System dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake in the pose model exported in the builder stage (PoseDetector loads it
# from the project root). No ultralytics/torch in the final image.
COPY --from=model-builder /build/yolov8n-pose-416x640.onnx ./yolov8n-pose-416x640.onnx

# Copy application code
COPY src/ ./src/
COPY config.yaml .

# Create non-root user for security
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8080/health')"

EXPOSE 8080

CMD ["python", "-m", "src.main"]
