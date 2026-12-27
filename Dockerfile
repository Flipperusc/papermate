FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOME=/home/papermate \
    APP_ENV=production \
    PORT=8501

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 papermate \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin papermate

COPY requirements.txt requirements-models.txt requirements-local.txt requirements.lock ./
RUN python -m pip install --disable-pip-version-check --default-timeout=120 -c requirements.lock -r requirements.txt \
    && python -m pip check

COPY app.py config.py ./
COPY .streamlit/config.toml ./.streamlit/config.toml
COPY src/ ./src/
COPY ui/ ./ui/
COPY scripts/ ./scripts/

RUN install -d -o papermate -g papermate /app/data /app/logs

USER papermate
EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=8s --start-period=35s --retries=3 \
    CMD curl -fsS --noproxy '*' "http://127.0.0.1:$PORT/_stcore/health" || exit 1

CMD ["sh", "-c", "python scripts/init_db.py && exec python -m streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT --server.fileWatcherType=none"]
