FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
WORKDIR /app

# Install the dependencies first, so a code change doesn't reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY . .

# Cloud Run's disk is memory: write studies and chart caches under /tmp.
ENV PORT=8080 STRATEGY_LAB_RUNS=/tmp/runs MPLCONFIGDIR=/tmp/matplotlib
CMD ["sh", "-c", "uv run --no-sync uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
