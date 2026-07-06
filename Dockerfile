# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile for Qwen 3.5 0.8B Vision — CPU-only inference API
#
# Target: GitHub Codespaces free tier (2 vCPU, 8 GB RAM)
# Image: python:3.11-slim (~150 MB base, no CUDA/GPU libraries)
# Model: mounted at runtime via -v, NOT baked into the image
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Prevent Python from buffering stdout/stderr — logs appear immediately,
# critical for debugging container startup in Codespaces.
ENV PYTHONUNBUFFERED=1

# Default env vars — overridable at `docker run` time
ENV MODEL_PATH=/model
ENV CPU_THREADS=2

WORKDIR /app

# ── Step 1: Install PyTorch CPU-only ────────────────────────────────────────
# Installed first, alone, from the CPU-only index URL.
# This prevents pip's resolver from pulling in a CUDA torch wheel
# transitively through another package (a known pip footgun).
# --no-cache-dir keeps the image lean.
# The CPU wheel is ~200-300 MB vs ~2 GB for CUDA.
RUN pip install --no-cache-dir \
    torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu

# ── Step 2: Install remaining Python dependencies ──────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# ── Step 3: Copy application code ──────────────────────────────────────────
COPY main.py .

EXPOSE 8000

# Single worker: the model lives in process memory and is not fork-safe.
# --timeout-keep-alive 65: keep connections alive longer than default to
# avoid dropped connections during long inferences (~10-17s).
CMD ["uvicorn", "main:app", \
     "--host", "0.0.0.0", \
     "--port", "8000", \
     "--workers", "1", \
     "--timeout-keep-alive", "65"]
