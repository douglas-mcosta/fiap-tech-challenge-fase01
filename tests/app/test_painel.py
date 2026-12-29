import json

import numpy as np
import pandas as pd
import pytest

from src.baseline.data_loader import RAIZ_PROJETO, carregar_splits
from src.diagnostico.caso import NOMES, carregar_modelos
from src.diagnostico.painel import LIMIARES, contar_erros, curva_do_limiar, evolucao, indicadores, resumir_uso
from src.monitoring.logger import load_recent_events

GENETICO = RAIZ_PROJETO / "experimentos" / "genetico"
COMPARACAO = json.loads((RAIZ_PROJETO / "results" / "comparison.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("nome", list(NOMES))
def test_simulador_bate_com_o_resultado_salvo(nome):
    dados, (pipeline, limiar) = carregar_splits(), carregar_modelos()[nome]["otimizado"]
    probabilidades = pipeline.predict_proba(dados.x_test)[:, 1]
    matriz = COMPARACAO[nome]["otimizado_teste"]["matriz_confusao"]
    assert contar_erros(probabilidades, dados.y_test, limiar) == (matriz["fn"], matriz["fp"])

    curva = curva_do_limiar(probabilidades, dados.y_test)
    assert limiar in LIMIARES and len(curva) == 91
    escolhido = curva[curva["limiar"] == limiar].iloc[0]
    assert (escolhido["nao_detectados"], escolhido["alarmes_falsos"]) == (matriz["fn"], matriz["fp"])
    assert curva["nao_detectados"].is_monotonic_increasing and curva["alarmes_falsos"].is_monotonic_decreasing


def test_indicadores_melhora_piora_e_empate():
    def versao(recall, fn, fp, accuracy):
        return {"recall": recall, "accuracy": accuracy, "matriz_confusao": {"fn": fn, "fp": fp}}

    lista = indicadores({"original_teste": versao(0.9, 4, 1, 0.95), "otimizado_teste": versao(0.975, 1, 2, 0.95)})
    assert [i.situacao for i in lista] == ["Melhorou", "Melhorou", "Piorou", "Igual"]
    assert (lista[0].atual, lista[1].anterior) == ("97,5%", "4")


@pytest.mark.parametrize("modelo", ["regressao_logistica", "knn"])
def test_evolucao_termina_no_resultado_das_execucoes(modelo):
    historico = pd.read_csv(GENETICO / "historico.csv")
    finais = pd.read_csv(GENETICO / "execucoes.csv").query("modelo == @modelo").groupby("experimento")["fitness"]
    dados = evolucao(historico, modelo)
    fim = dados[dados["geracao"] == dados["geracao"].max()].set_index("experimento")
    assert list(fim.index) == ["A", "B", "C"] and not dados.isna().any().any()
    assert np.allclose(fim["media"], finais.mean()) and np.allclose(fim["maximo"], finais.max())
    assert np.allclose(fim["minimo"], finais.min())


def test_uso_separa_as_origens_das_explicacoes():
    eventos = [
        {"event_type": "model_inference", "model_name": "knn_optimized", "prediction_label": "Maligno", "latency_ms": 2.0},
        {"event_type": "model_inference", "model_name": "knn_optimized", "prediction_label": "Benigno", "latency_ms": 4.0},
        {"event_type": "llm_interpretation", "llm_model": "gpt-4o-mini", "success": True},
        {"event_type": "llm_interpretation", "llm_model": "gpt-4o-mini", "success": False},
        {"event_type": "llm_interpretation", "llm_model": "fallback-template", "success": True},
        {"event_type": "ga_experiment"},
    ]
    uso = resumir_uso(eventos)
    assert (uso["previsoes"], uso["tempo_tipico"], uso["explicacoes"], uso["falhas"]) == (2, "3,0 ms", 3, 1)
    assert sorted(uso["origens"].values()) == [1, 1, 1] and uso["classes"][("knn", "Maligno")] == 1
    assert resumir_uso([])["tempo_tipico"] == "sem dados"


def test_linha_invalida_no_log_e_ignorada(tmp_path):
    arquivo = tmp_path / "log.jsonl"
    arquivo.write_text('{"event_type": "x"}\n{quebrada\n[1]\n\n', encoding="utf-8")
    assert load_recent_events(log_file=arquivo) == [{"event_type": "x"}]
