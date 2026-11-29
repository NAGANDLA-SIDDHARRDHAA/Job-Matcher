# ---- Stage 1: build the virtualenv and download the embedding model ----
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
WORKDIR /build
# CPU-only torch first, from PyTorch's CPU index (the documented install method).
# It comes BEFORE "COPY requirements.txt" on purpose: editing requirements.txt (for example
# adding pandas) then does not invalidate this layer, so torch is not downloaded again.
# The version here MUST match torch==2.15.0 in requirements.txt.
RUN pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install -r requirements.txt
# Bake the embedding model into the image (own layer, after dependencies).
ENV HF_HOME=/opt/hf
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
 && chmod -R a+rX /opt/hf

# ---- Stage 2: runtime image ----
FROM python:3.12-slim
RUN useradd --create-home --uid 1000 app
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/hf /opt/hf
ENV PATH="/opt/venv/bin:$PATH" \
    HF_HOME=/opt/hf \
    HF_HUB_OFFLINE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app
WORKDIR /app
# Code last, so code edits do not invalidate the dependency and model layers.
COPY app ./app
COPY tests ./tests
# schema.sql is needed by the database tests (they create a throwaway database from it).
COPY sql ./sql
# The loader is baked in so it runs in the app container (data/ is mounted read-only at /app/data).
COPY scripts/load_data.py ./scripts/load_data.py
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
