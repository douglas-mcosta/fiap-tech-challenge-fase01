"""Aba "Executar o algoritmo": roda o algoritmo de verdade, pela tela, sem gravar resultados."""

import hashlib
import sys
import time
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

RAIZ = Path(__file__).resolve().parents[2]
sys.path.append(str(RAIZ / "app"))
import treinar


@pytest.fixture
def registros(monkeypatch):
    dados = []
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setattr(treinar, "log_ga_experiment", lambda **d: dados.append(d))
    return dados


def abrir(modelo="knn", **estado):
    app = AppTest.from_file(str(RAIZ / "app" / "app.py"), default_timeout=60)
    app.session_state["modelo"] = modelo
    for chave, valor in estado.items():
        app.session_state[chave] = valor
    return app.run()


def ate_o_fim(app, limite=60):
    inicio = time.monotonic()
    while app.session_state["execucao_ga"]["andando"]:
        assert time.monotonic() - inicio < limite, "a execução não terminou"
        time.sleep(0.3)
        app.run()
        assert not app.exception
    return app


def assinatura():
    pastas = (RAIZ / "experimentos" / "genetico", RAIZ / "results")
    return {a: hashlib.md5(a.read_bytes()).hexdigest() for p in pastas for a in p.glob("*.*")}


@pytest.mark.parametrize("modelo", ["knn", "logistic_regression"])
def test_execucao_vencedora_repete_o_relatorio_sem_alterar_arquivos(modelo, registros):
    antes = assinatura()
    app = abrir(modelo)
    posicoes = list(app.main.children)
    app.button(key="executar_ga").click().run()
    assert list(app.main.children) == posicoes  # se as abas mudam de posição, a tela volta para a primeira
    assert app.button(key="executar_ga").disabled and not app.button(key="parar_ga").disabled
    ate_o_fim(app)
    assert any("idêntico" in i.value for i in app.info)
    assert any("parou na geração" in s.value for s in app.success)
    assert not app.button(key="executar_ga").disabled
    app.run()
    assert len(registros) == 1  # novas atualizações da tela não repetem o registro
    assert assinatura() == antes


def test_personalizado_respeita_os_parametros_e_permite_rever(registros):
    app = abrir(experimento_knn="livre")
    app.slider(key="populacao").set_value(6)
    app.slider(key="geracoes").set_value(2)
    app.run()
    app.button(key="executar_ga").click().run()
    ate_o_fim(app)
    rodada = app.session_state["execucao_ga"]
    assert rodada["configuracao"].populacao == 6 and len(rodada["execucao"].estados) == 3
    assert not any("relatório, e o" in i.value for i in app.info)
    rever = next(s for s in app.slider if s.label == "Rever a geração")
    rever.set_value(0).run()
    assert next(m for m in app.metric if m.label == "Geração").value == "0"


def test_parar_interrompe_e_libera_os_controles(registros):
    app = abrir(experimento_knn="B")
    app.button(key="executar_ga").click().run()
    app.button(key="parar_ga").click().run()
    execucao = app.session_state["execucao_ga"]["execucao"]
    execucao.join(timeout=30)
    assert not app.exception and not execucao.is_alive()
    assert not app.button(key="executar_ga").disabled and registros == []


def test_falha_aparece_na_tela(registros, monkeypatch):
    def quebrar(self):
        self.erro = ValueError("falha de teste")

    monkeypatch.setattr(treinar.Execucao, "run", quebrar)
    app = abrir()
    app.button(key="executar_ga").click().run()
    assert not app.exception and any("falha de teste" in e.value for e in app.error)
