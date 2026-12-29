from src.baseline.data_loader import carregar_splits
from src.llm import interpreter as modulo
from src.llm.evaluator import evaluate_interpretation_text
from src.llm.interpreter import ClinicalLLMInterpreter, extract_top_deviating_features, traduzir

METRICAS = {"accuracy": 0.98, "recall": 0.97, "precision": 0.97, "f1": 0.97, "roc_auc": 0.99}


def _explicar(cliente=None, chave="", probabilidade=0.1436):
    s = carregar_splits()
    fatores = traduzir(extract_top_deviating_features(s.x_test.iloc[0], s.x_train, s.y_train))
    resposta = ClinicalLLMInterpreter(api_key=chave, client=cliente).interpret(
        "knn", "Benigno", probabilidade, 0.23, METRICAS, fatores
    )
    return resposta, fatores


def test_texto_padrao_recebe_nota_maxima_e_nao_cita_colunas():
    resposta, fatores = _explicar()
    nota = evaluate_interpretation_text(resposta.content, "Benigno", 14.36, [f["feature"] for f in fatores])
    assert resposta.used_fallback and nota["total_score"] == 100
    assert "_mean" not in resposta.content and "_worst" not in resposta.content


def test_rubrica_aceita_uma_ou_duas_casas_e_recusa_outro_valor():
    def fidelidade(texto):
        return evaluate_interpretation_text(texto, "Benigno", 14.36, [])["fidelity_score"]

    for certo in ("14,36%", "14.4%", "14%", "14,36 %"):
        assert fidelidade(f"Benigno, com {certo}") == 25
    for errado in ("41,4%", "114,4%", "15%"):
        assert fidelidade(f"Benigno, com {errado}") == 15


def test_chave_nao_vai_para_o_log(monkeypatch):
    chave = "sk-teste-ABC123"
    registros = []
    monkeypatch.setattr(modulo, "log_llm_call", lambda **dados: registros.append(dados))

    class ClienteComErro:
        @property
        def chat(self):
            raise RuntimeError(f"Incorrect API key provided: {chave}. Outra: sk-proj-XYZ")

    resposta, _ = _explicar(ClienteComErro(), chave)
    assert resposta.used_fallback and registros[0]["success"] is False
    assert "sk-" not in registros[0]["error"] and "Incorrect API key" in registros[0]["error"]
