# syntax=docker/dockerfile:1

# ---- builder: install deps into an isolated venv ----
FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app
COPY requirements.txt .
RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ---- runtime: slim image, non-root, venv only ----
FROM python:3.12-slim AS runtime

LABEL org.opencontainers.image.title="CheapoRouto" \
      org.opencontainers.image.description="Cache-aware cheapest-provider gateway for OpenRouter" \
      org.opencontainers.image.source="https://github.com/cheaporouto/cheaporouto" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    DATA_DIR=/data

RUN useradd --create-home --uid 10001 cheaporouto \
 && mkdir -p /data \
 && chown -R cheaporouto:cheaporouto /data

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=cheaporouto:cheaporouto cheaporouto ./cheaporouto

USER cheaporouto
VOLUME ["/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status == 200 else 1)"

STOPSIGNAL SIGTERM
CMD ["uvicorn", "cheaporouto.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
