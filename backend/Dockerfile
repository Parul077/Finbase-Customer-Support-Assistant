FROM python:3.11-slim

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight cloud dependencies (NO PyTorch / CUDA / transformers!)
# Uses ONNXMiniLM_L6_V2 (79 MB ONNX from Chroma S3 CDN) -> ~220 MB RAM, ZERO API quota!
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Pre-cache the 79 MB ONNX MiniLM model from Chroma's fast AWS S3 CDN (NOT rate-limited HF Hub!)
RUN python -c "from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2; fn = ONNXMiniLM_L6_V2(); fn(['finbase warmup'])"

# Copy backend source, PDFs, pre-extracted chunks, and precomputed MiniLM vectors (732 KB)
COPY app ./app
COPY data ./data

ENV EMBEDDING_PROVIDER=onnx \
    EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Boots in <2 seconds, loads all 1,034 precomputed vectors into ChromaDB in <1 second!
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
