FROM python:3.11-bullseye

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH \
    NLTK_DATA=/usr/local/nltk_data \
    PORT=8501

WORKDIR /app

# Build and install SQLite 3.45.0 to fix ChromaDB compatibility
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
       build-essential gcc wget \
    && cd /tmp \
    && wget https://www.sqlite.org/2024/sqlite-autoconf-3450000.tar.gz \
    && tar xzf sqlite-autoconf-3450000.tar.gz \
    && cd sqlite-autoconf-3450000 \
    && ./configure --prefix=/usr/local \
    && make \
    && make install \
    && ldconfig \
    && cd /app \
    && rm -rf /tmp/sqlite-* \
    && apt-get remove -y build-essential gcc wget \
    && apt-get install -y --no-install-recommends build-essential gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-prod.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements-prod.txt

# nltk.download("stopwords") is commented out in metadata_inference.py, so a
# fresh container has no corpora - pre-download at build time instead.
RUN python -m nltk.downloader -d /usr/local/nltk_data punkt punkt_tab stopwords

# vector_store/store.py uses chromadb's DefaultEmbeddingFunction, which lazily
# downloads an ~80MB ONNX model (all-MiniLM-L6-v2) from S3 on first use - and
# that first use happens at import time (seeding the DB on an empty
# collection), i.e. during the very first Streamlit script run after a
# container starts. On a fresh Render deploy that means every cold start
# (and every free-tier spin-down/spin-up) re-downloads the model before the
# app can render anything. Bake it into the image instead, same pattern as
# the nltk corpora above, so startup never depends on that network call.
RUN python -c "from chromadb.utils.embedding_functions import DefaultEmbeddingFunction; DefaultEmbeddingFunction()(['warm up the onnx model cache'])"

COPY . .

RUN mkdir -p /app/DB/auditCSVFiles /app/vector_store

EXPOSE 8501

# Render injects its own $PORT at runtime and expects the service to bind to
# it; we fall back to 8501 (the ENV default above) for any other environment
# (e.g. docker-compose, `docker run` without -e PORT). The exec-form CMD
# can't expand env vars, so use a shell so $PORT is resolved at container
# start, not at build time.
CMD streamlit run app.py --server.address=0.0.0.0 --server.port="${PORT:-8501}" --server.headless=true