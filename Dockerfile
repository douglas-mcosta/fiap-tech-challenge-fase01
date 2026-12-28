FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PORT=8501

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data ./data
COPY src ./src
COPY app ./app
COPY requisitos ./requisitos

# Executa baseline + experimentos do Algoritmo Genético durante o build
# para que a aplicação suba instantaneamente com modelos otimizados prontos.
RUN python -m src.genetic.experiments && python -m src.llm.evaluator

EXPOSE 8501

CMD ["sh", "-c", "streamlit run app/app.py --server.port=${PORT:-8501} --server.address=0.0.0.0 --server.headless=true"]
