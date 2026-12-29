import pytest

from src.monitoring import logger


@pytest.fixture(autouse=True)
def log_temporario(tmp_path, monkeypatch):
    """Impede que os testes gravem em `logs/events.jsonl`, que o app mostra ao usuário."""
    monkeypatch.setattr(logger, "ARQUIVO_LOGS_JSONL", tmp_path / "eventos.jsonl")
