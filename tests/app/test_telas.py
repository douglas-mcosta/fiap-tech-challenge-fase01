"""Abre o app de verdade, com `AppTest`, sem chamar a OpenAI nem gravar no log real."""

import io
import sys
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.baseline.data_loader import carregar_dataset
from src.llm import interpreter

APP = str(Path(__file__).resolve().parents[2] / "app" / "app.py")
sys.path.append(str(Path(APP).parent))
import analisar


@pytest.fixture
def previsoes(monkeypatch):
    registros = []
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(analisar, "log_inference", lambda *dados: registros.append(dados))
    monkeypatch.setattr(interpreter, "log_llm_call", lambda **dados: None)
    return registros


def abrir(**estado):
    app = AppTest.from_file(APP, default_timeout=60)
    for chave, valor in estado.items():
        app.session_state[chave] = valor
    app.run()
    assert not app.exception
    return app


def textos(app):
    return " ".join(str(e.value) for tipo in ("markdown", "subheader", "caption", "error", "warning", "info", "success")
                    for e in app.get(tipo))


@pytest.mark.parametrize("modelo", ["logistic_regression", "knn"])
def test_caso_da_base_mostra_os_tres_resultados(modelo, previsoes):
    app = abrir(modelo=modelo)
    tela = textos(app)
    assert "O otimizado identificou um caso maligno que o original não detectou." in tela
    posicoes = [tela.index(t) for t in ("**Diagnóstico real**", "**Original (Fase 1)**", "**Otimizado (algoritmo")]
    assert posicoes == sorted(posicoes)
    assert "✅ Acertou" in tela and "❌ Errou" in tela
    app.selectbox(key="situacao").set_value("Qualquer paciente do teste").run()
    assert len(app.selectbox(key="paciente").options) == 114 and not app.exception


def test_explicacao_some_ao_trocar_de_paciente_e_log_nao_repete(previsoes):
    app = abrir(situacao="Qualquer paciente do teste")
    app.button(key="explicar").click().run()
    assert "Fonte: texto padrão" in textos(app) and len(previsoes) == 1
    app.selectbox(key="paciente").set_value(5).run()
    assert "Fonte:" not in textos(app) and len(previsoes) == 2


def test_chave_digitada_nao_aparece_e_a_falha_vira_texto_padrao(previsoes, monkeypatch):
    class ClienteComErro:
        def __init__(self, **_):
            pass

        @property
        def chat(self):
            raise RuntimeError("sem conexão")

    monkeypatch.setattr(interpreter, "OpenAI", ClienteComErro)
    app = abrir()
    app.text_input(key="chave_openai").set_value("sk-segredo-123").run()
    app.button(key="explicar").click().run()
    assert not app.exception
    assert "A OpenAI não respondeu" in textos(app) and "sk-segredo" not in textos(app)


def test_chave_do_ambiente_nao_vai_para_o_campo(previsoes, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-do-ambiente")
    campo = abrir().text_input(key="chave_openai")
    assert campo.value == "" and "sk-" not in campo.placeholder


def test_dados_digitados(previsoes):
    app = abrir(forma="Digitar dados")
    assert "**Diagnóstico real**" not in textos(app)
    analisar_dados = lambda: next(b for b in app.button if b.label == "Analisar").click().run()
    analisar_dados()
    assert "Não informado" in textos(app) and "Acertou" not in textos(app)
    app.number_input(key="campo_radius_mean").set_value(500.0)
    analisar_dados()
    assert "fora da faixa" in textos(app) and "**Diagnóstico real**" in textos(app)
    app.number_input(key="campo_radius_mean").set_value(-1.0)
    analisar_dados()
    assert "valor negativo" in textos(app) and "**Diagnóstico real**" not in textos(app)


def test_csv(previsoes, monkeypatch):
    x, y = carregar_dataset()
    arquivo = {}
    monkeypatch.setattr(st, "file_uploader", lambda *a, **k: io.BytesIO(arquivo["conteudo"]))

    arquivo["conteudo"] = x.head(3).assign(diagnosis=["M", None, "B"]).to_csv(index=False).encode()
    app = abrir(forma="Enviar CSV")
    assert list(app.dataframe[0].value["Diagnóstico real"]) == ["Maligno", "Não informado", "Benigno"]
    app.selectbox(key="linha").set_value(2).run()
    assert "Sem diagnóstico conhecido" in textos(app)

    arquivo["conteudo"] = x.head(3).drop(columns=["area_mean"]).to_csv(index=False).encode()
    app = abrir(forma="Enviar CSV")
    assert "area_mean" in textos(app) and "**Diagnóstico real**" not in textos(app)


def valores(app):
    return {m.label: m.value for m in app.metric}


@pytest.mark.parametrize("modelo, fn, fp", [("logistic_regression", 1, 1), ("knn", 1, 2)])
def test_dashboard_e_simulador(modelo, fn, fp, previsoes):
    app = abrir(modelo=modelo)
    antes = textos(app)
    assert "Leia com cautela" in antes and "Só demonstração" in antes
    assert valores(app)["Malignos não detectados com este limiar"] == f"{fn} de 42"
    assert valores(app)["Alarmes falsos com este limiar"] == f"{fp} de 72"

    app.select_slider(key=f"limiar_{modelo}").set_value(95).run()
    assert not app.exception
    assert valores(app)["Alarmes falsos com este limiar"] == "0 de 72"
    assert valores(app)["Malignos não detectados"] == str(fn)  # o indicador do topo não muda
    assert textos(app) == antes and len(previsoes) == 1  # nem a análise do paciente, nem o log

    app.button(key="voltar_limiar").click().run()
    assert valores(app)["Malignos não detectados com este limiar"] == f"{fn} de 42"


def test_dashboard_sem_arquivos_do_experimento_e_sem_log(previsoes, monkeypatch, tmp_path):
    import resultados

    monkeypatch.setattr(resultados, "GENETICO", tmp_path)
    resultados.carregar.clear()
    try:
        tela = textos(abrir())
    finally:
        resultados.carregar.clear()
    assert "python src/validar_aninhado.py" in tela and "python src/otimizar.py" in tela
    assert "Nenhum evento registrado ainda" in tela
