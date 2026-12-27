FROM python:3.11-slim

WORKDIR /app

# Install minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight cloud dependencies (NO PyTorch / CUDA / transformers!)
# Uses Google Gemini Embedding API at runtime -> <180 MB RAM (safe on Render 512 MB Free Tier).
COPY requirements-cloud.txt .
RUN pip install --no-cache-dir -r requirements-cloud.txt

# Copy backend source and FinBase knowledge-base PDFs
COPY app ./app
COPY data ./data

ENV EMBEDDING_PROVIDER=gemini \
    GEMINI_EMBEDDING_MODEL=models/gemini-embedding-001 \
    GEMINI_EMBEDDING_DIM=768 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=15s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:${PORT:-8000}/health || exit 1

# Auto-builds ChromaDB vector store on first startup using GEMINI_API_KEY (~15-30s).
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
