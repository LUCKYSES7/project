FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=8000 \
    DB_PATH=/app/data/tricore_ai.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY weight_engine.py storage.py llm_client.py orchestrator.py server.py index.html test_smoke.py .env.example ./

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
