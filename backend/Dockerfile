FROM python:3.11-slim

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first (~200 MB instead of ~2.5 GB CUDA build)
# Saves major build time, disk space, and RAM on cloud hosts like Render / HF Spaces.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend source and FinBase knowledge-base PDFs
COPY app ./app
COPY data ./data

# Safer Hugging Face download settings (avoid hanging unauthenticated builds)
ENV EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    HF_HOME=/app/.cache/huggingface \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    HF_HUB_ETAG_TIMEOUT=30 \
    HF_HUB_DOWNLOAD_TIMEOUT=120 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Note: FastAPI lifespan automatically builds the ChromaDB vector store from ./data
# on first startup if ./vector_store is empty or missing.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
