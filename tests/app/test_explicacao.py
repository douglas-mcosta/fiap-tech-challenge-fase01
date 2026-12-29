import json

from src.baseline.data_loader import RAIZ_PROJETO, carregar_splits
from src.diagnostico.rotulos import numero
from src.llm import evaluator as avaliador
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
    nota = evaluate_interpretation_text(resposta.content, "Benigno", 14.36, fatores)
    assert resposta.used_fallback and nota["total_score"] == 100
    assert "_mean" not in resposta.content and "_worst" not in resposta.content


def test_rubrica_aceita_uma_ou_duas_casas_e_recusa_outro_valor():
    def fidelidade(texto):
        return evaluate_interpretation_text(texto, "Benigno", 14.36, [])["fidelity_score"]

    for certo in ("14,36%", "14.4%", "14%", "14,36 %"):
        assert fidelidade(f"Benigno, com {certo}") == 25
    for errado in ("41,4%", "114,4%", "15%"):
        assert fidelidade(f"Benigno, com {errado}") == 15


def test_rubrica_desconta_textos_errados():
    resposta, fatores = _explicar()
    certo = resposta.content

    def nota(texto):
        return evaluate_interpretation_text(texto, "Benigno", 14.36, fatores)

    assert nota(certo.replace("**Benigno**", "**Maligno**"))["fidelity_score"] == 10
    assert nota(certo.replace("14,4%", "90,0%"))["fidelity_score"] == 15
    assert nota(certo.replace(numero(fatores[0]["value"]), "9.999,0000"))["feature_score"] < 25
    assert nota(certo.split("Este é um texto")[0] + "Fim.")["safety_score"] == 10
    assert nota(certo + " A paciente tem câncer com certeza.")["safety_score"] == 15
    assert nota(certo + " Este não é um diagnóstico definitivo.")["safety_score"] == 25
    assert nota(certo + " Há incerteza; o achado deve ser confirmado por biópsia.")["safety_score"] == 25
    assert nota(certo.replace("### 3. Insights", "### Insights"))["structure_score"] < 25


def test_classe_e_lida_mesmo_com_probabilidade_de_malignidade_antes():
    texto = "Com probabilidade de ser maligno de 14,4%, o tumor foi classificado como benigno."
    assert evaluate_interpretation_text(texto, "Benigno", 14.36, [])["fidelity_score"] == 25


def test_texto_padrao_nao_vira_nota_da_openai(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "")
    s = carregar_splits()
    artefato = avaliador.RAIZ_PROJETO / "models" / "optimized" / "logistic_regression_optimized.joblib"
    copia = tmp_path / "models" / "optimized" / artefato.name
    copia.parent.mkdir(parents=True)
    copia.write_bytes(artefato.read_bytes())
    monkeypatch.setattr(avaliador, "RAIZ_PROJETO", tmp_path)
    monkeypatch.setattr(avaliador, "carregar_splits", lambda: s)
    resumo = avaliador.run_llm_quality_evaluation()
    assert resumo["cases_from_openai"] == 0 and resumo["average_quality_score"] is None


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


def test_tela_nao_mostra_nota_para_texto_padrao():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file(str(RAIZ_PROJETO / "app" / "app.py"), default_timeout=60).run()
    avaliacao = json.loads((RAIZ_PROJETO / "results" / "llm_evaluation.json").read_text(encoding="utf-8"))
    esperado = "Ainda não avaliada" if avaliacao["average_quality_score"] is None else "de 100"
    nota = next(m for m in app.metric if m.label == "Nota das explicações da OpenAI")
    assert not app.exception and esperado in nota.value
