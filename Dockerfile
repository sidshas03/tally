FROM python:3.14-slim
COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /usr/local/bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev
# data/ and reports/models.pkl are mounted at runtime (licence: Olist is CC BY-NC-SA)
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8000/health')"
CMD ["uv", "run", "--no-sync", "python", "-c", "import uvicorn; from pathlib import Path; from tally.service import Engine, create_app; uvicorn.run(create_app(Engine(Path('data/raw'), Path('data/derived'), Path('reports/models.pkl'), Path('/state/journal.db'))), host='0.0.0.0', port=8000)"]
