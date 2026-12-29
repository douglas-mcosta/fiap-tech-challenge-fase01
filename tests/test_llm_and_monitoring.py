"""Testes unitários da camada LLM (OpenAI mockado + fallback), rubrica e logging."""

from types import SimpleNamespace

from src.baseline.data_loader import carregar_splits
from src.llm.evaluator import evaluate_interpretation_text
from src.llm.interpreter import ClinicalLLMInterpreter, extract_top_deviating_features
from src.llm.prompts import build_diagnostic_prompt
from src.monitoring.logger import load_recent_events, log_inference


class _FakeOpenAIClient:
    """Cliente OpenAI simulado para testes determinísticos sem custo de API."""

    def __init__(self, reply_text: str):
        self._reply = reply_text
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._reply))],
            usage=SimpleNamespace(prompt_tokens=180, completion_tokens=120),
        )


def test_prompt_e_interpretacao_openai_mockado():
    splits = carregar_splits()
    row = splits.x_test.iloc[0]
    top_feats = extract_top_deviating_features(row, splits.x_train, splits.y_train, top_k=5)
    assert len(top_feats) == 5

    prompt = build_diagnostic_prompt(
        model_name="logistic_regression",
        prediction_label="Maligno",
        probability_malignant=0.92,
        threshold=0.45,
        model_metrics={"accuracy": 0.97, "recall": 0.98, "precision": 0.95, "f1": 0.96, "roc_auc": 0.99},
        top_features=top_feats,
        clinical_notes="Nódulo palpável em quadrante superior externo.",
    )
    assert "92.00%" in prompt
    assert "Nódulo palpável" in prompt

    fake_reply = (
        "### 1. Resumo do Resultado\n"
        "Classificação sugerida: Maligno (probabilidade de 92.0%).\n"
        "### 2. Fatores Celulares Mais Relevantes\n"
        f"- {top_feats[0]['feature']}, {top_feats[1]['feature']} e {top_feats[2]['feature']}.\n"
        "### 3. Insights Acionáveis para a Equipe Médica\n"
        "- Recomenda-se correlação com biópsia.\n"
        "### 4. Limitações e Aviso Clínico\n"
        "Ferramenta de apoio; a decisão final pertence ao médico."
    )
    interpreter = ClinicalLLMInterpreter(model="gpt-4o-mini", client=_FakeOpenAIClient(fake_reply))
    resp = interpreter.interpret(
        model_name="logistic_regression",
        prediction_label="Maligno",
        probability_malignant=0.92,
        threshold=0.45,
        model_metrics={"accuracy": 0.97, "recall": 0.98, "precision": 0.95, "f1": 0.96, "roc_auc": 0.99},
        top_features=top_feats,
    )
    assert resp.provider == "openai"
    assert resp.used_fallback is False
    assert resp.prompt_tokens == 180

    rubric = evaluate_interpretation_text(
        text=resp.content,
        expected_label="Maligno",
        expected_prob_pct=92.0,
        top_feature_names=[f["feature"] for f in top_feats],
    )
    assert rubric["total_score"] == 100.0


def test_fallback_local_quando_sem_chave():
    splits = carregar_splits()
    top_feats = extract_top_deviating_features(splits.x_test.iloc[0], splits.x_train, splits.y_train, top_k=3)
    interpreter = ClinicalLLMInterpreter(api_key="")
    resp = interpreter.interpret(
        model_name="knn",
        prediction_label="Benigno",
        probability_malignant=0.08,
        threshold=0.50,
        model_metrics={"accuracy": 0.96, "recall": 0.95, "precision": 0.97, "f1": 0.96, "roc_auc": 0.98},
        top_features=top_feats,
    )
    assert resp.used_fallback is True
    assert "### 1. Resumo do Resultado" in resp.content


def test_logging_estruturado_jsonl(tmp_path):
    log_file = tmp_path / "test_events.jsonl"
    log_inference(
        model_name="logistic_regression_optimized",
        prediction=1,
        probability_malignant=0.87,
        latency_ms=4.2,
        log_file=log_file,
    )
    eventos = load_recent_events(log_file=log_file)
    assert len(eventos) == 1 and eventos[0]["prediction_label"] == "Maligno"
    assert load_recent_events() == []  # o log padrão, aqui temporário, não recebeu nada
