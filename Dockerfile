FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY windpower windpower
COPY api api
COPY web web
RUN pip install --no-cache-dir ".[api]"
USER nobody
EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
