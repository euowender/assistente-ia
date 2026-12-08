FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY web ./web
COPY docs_exemplo ./docs_exemplo
COPY avaliacao ./avaliacao

RUN pip install --no-cache-dir .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/saude', timeout=3)" || exit 1

CMD ["python", "-m", "assistente_ia", "servir", "--host", "0.0.0.0", "--porta", "8000"]
