"""Logging estruturado (JSONL) e tracking de desempenho para AG, inferência e LLM."""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.baseline.data_loader import RAIZ_PROJETO

PASTA_LOGS = RAIZ_PROJETO / "logs"
ARQUIVO_LOGS_JSONL = PASTA_LOGS / "events.jsonl"


class JsonFormatter(logging.Formatter):
    """Formata registros de log como JSON estruturado."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "event_data", None)
        if isinstance(extra_data, dict):
            payload.update(extra_data)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "tech_challenge_fase2", log_file: Path | None = None) -> logging.Logger:
    """Retorna o logger com saída em JSONL e no console. Troca de arquivo quando `log_file` muda."""
    log_file = Path(log_file or ARQUIVO_LOGS_JSONL)
    logger = logging.getLogger(name)
    if getattr(logger, "arquivo_atual", None) == log_file:
        return logger

    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    logger.setLevel(getattr(logging, level_name, logging.INFO))

    log_file.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(JsonFormatter())
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(console_handler)

    logger.propagate = False
    logger.arquivo_atual = log_file
    return logger


def log_event(
    event_type: str,
    message: str,
    data: dict[str, Any],
    level: str = "INFO",
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Registra um evento estruturado de monitoramento."""
    logger = get_logger("tech_challenge_fase2", log_file=log_file)
    event_payload = {"event_type": event_type, **data}
    log_method = getattr(logger, level.lower(), logger.info)
    log_method(message, extra={"event_data": event_payload})
    return event_payload


def log_ga_experiment(
    experiment_id: str,
    model_name: str,
    ga_config: dict[str, Any],
    best_fitness: float,
    duration_seconds: float,
    best_params: dict[str, Any],
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Registra o resultado e a performance de um experimento de Algoritmo Genético."""
    return log_event(
        event_type="ga_experiment",
        message=f"Experimento AG '{experiment_id}' concluído para {model_name}",
        data={
            "experiment_id": experiment_id,
            "model_name": model_name,
            "ga_config": ga_config,
            "best_fitness": round(best_fitness, 4),
            "duration_seconds": round(duration_seconds, 3),
            "best_params": best_params,
        },
        log_file=log_file,
    )


def log_inference(
    model_name: str,
    prediction: int,
    probability_malignant: float,
    latency_ms: float,
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Registra uma inferência do modelo de diagnóstico para tracking de desempenho."""
    return log_event(
        event_type="model_inference",
        message=f"Inferência executada pelo modelo {model_name}",
        data={
            "model_name": model_name,
            "prediction": int(prediction),
            "prediction_label": "Maligno" if prediction == 1 else "Benigno",
            "probability_malignant": round(float(probability_malignant), 4),
            "latency_ms": round(float(latency_ms), 2),
        },
        log_file=log_file,
    )


def log_llm_call(
    llm_model: str,
    latency_ms: float,
    prompt_tokens: int | None,
    completion_tokens: int | None,
    success: bool,
    error: str | None = None,
    log_file: Path | None = None,
) -> dict[str, Any]:
    """Registra métricas de latência, uso de tokens e status de chamadas à OpenAI."""
    return log_event(
        event_type="llm_interpretation",
        message=f"Chamada LLM ({llm_model}) {'concluída' if success else 'falhou'}",
        data={
            "llm_model": llm_model,
            "latency_ms": round(float(latency_ms), 2),
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "success": success,
            "error": error,
        },
        level="INFO" if success else "ERROR",
        log_file=log_file,
    )


def load_recent_events(limit: int = 100, log_file: Path | None = None) -> list[dict[str, Any]]:
    """Carrega os eventos mais recentes registrados no arquivo JSONL."""
    log_file = Path(log_file or ARQUIVO_LOGS_JSONL)
    if not log_file.exists():
        return []
    lines = log_file.read_text(encoding="utf-8").splitlines()
    events: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict):
            events.append(event)
    return list(reversed(events))
