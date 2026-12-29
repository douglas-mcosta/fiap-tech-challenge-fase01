FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    PORT=8501

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && python -m ipykernel install --name fiap-tech-challenge-fase01 \
       --display-name "Python (fiap-tech-challenge-fase01)"

COPY database/ database/
COPY src/ src/
COPY app/ app/
COPY experimentos/ experimentos/
COPY tech-challenge.ipynb README.md ./
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN sed -i 's/\r$//' /usr/local/bin/docker-entrypoint.sh \
    && chmod +x /usr/local/bin/docker-entrypoint.sh

# Modelo da Fase 1, modelos otimizados e avaliação da LLM ficam prontos na imagem.
RUN python src/train.py \
    && python src/gerar_artefatos.py \
    && python -m src.llm.evaluator

EXPOSE 8501 8888

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/_stcore/health')" || exit 1

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["app"]
