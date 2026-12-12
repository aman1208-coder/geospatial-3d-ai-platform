FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    RAG_DOCS_ROOT=/repo \
    RAG_INDEX_DIR=/data/rag_index

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --home /app agent \
    && mkdir -p /data/rag_index /repo \
    && chown -R agent:agent /data

COPY services/mcp-agent/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY services/mcp-agent/ ./
# Approved RAG sources only: README.md, docs/*.md, docs/model-cards/*.md
COPY README.md /repo/README.md
COPY docs/ /repo/docs/

USER agent
EXPOSE 8003
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD curl -fsS http://localhost:8003/health || exit 1
CMD ["uvicorn", "agent.server:app", "--host", "0.0.0.0", "--port", "8003"]
