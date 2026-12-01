# VietLabor AI - application image (Streamlit UI + RAG pipeline).
# The LLM (Ollama) and graph database (Neo4j) run as separate services, see
# docker-compose.yml. Corpus, indexes and the embedding model cache are mounted
# as volumes because they are large and gitignored.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# libgl1/libglib2.0-0: required by opencv (pulled in by rapidocr-onnxruntime).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 vietlabor \
    && useradd --uid 10001 --gid vietlabor --create-home --home-dir /home/vietlabor --shell /usr/sbin/nologin vietlabor

WORKDIR /app

# CPU-only torch keeps the image ~2 GB smaller; embeddings/reranker run fine on
# CPU, the heavy LLM work happens in the Ollama container.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu "torch>=2.0.0"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=vietlabor:vietlabor . .

RUN mkdir -p /app/storage /hf-cache /home/vietlabor/.streamlit \
    && install -d -m 0700 /home/vietlabor/.local/state/VietLaborAI \
    && chown -R vietlabor:vietlabor /app /hf-cache /home/vietlabor

# Inside the container the app must listen on all interfaces; docker-compose
# still publishes it on 127.0.0.1 only.
ENV HOME=/home/vietlabor \
    VIETLABOR_HOST=0.0.0.0 \
    VIETLABOR_PORT=8501

USER vietlabor

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health || exit 1

CMD ["python", "-m", "app.main"]
