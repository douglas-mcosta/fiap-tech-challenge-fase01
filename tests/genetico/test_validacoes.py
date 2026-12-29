import pandas as pd
import pytest

import validar_aninhado
from genetico.busca_aleatoria import buscar
from genetico.dados import dados_de_desenvolvimento
from genetico.espaco import ESPACOS, INDIVIDUOS_ORIGINAIS, individuo_valido
from genetico.fitness import avaliar_individuo, criar_particoes
from otimizar import ler_configuracao
from train import carregar_dados


def test_parte_avaliada_nunca_chega_ao_algoritmo(monkeypatch):
    recebidos = []
    executar_real = validar_aninhado.executar

    def executar_vigiado(modelo, experimento, semente, configuracao, x, y, particoes):
        assert x.index.equals(y.index)
        recebidos.append((modelo, frozenset(x.index)))
        return executar_real(modelo, experimento, semente, configuracao, x, y, particoes)

    monkeypatch.setattr(validar_aninhado, "executar", executar_vigiado)
    config = {**ler_configuracao(rapido=True), "sementes": [1], "experimentos": {
        "A": {"populacao": 4, "taxa_de_mutacao": 0.1}
    }}
    x, y = carregar_dados()
    previsoes, escolhas = validar_aninhado.validar(config, x, y, partes=3, repeticoes=1)

    assert len(escolhas) == len(recebidos) == 6
    for modelo in ESPACOS:
        do_modelo = previsoes[previsoes["modelo"] == modelo]
        # Cada registro é avaliado exatamente uma vez por repetição.
        assert sorted(do_modelo["registro"]) == list(range(len(x)))
        avaliados = [frozenset(x.index[g["registro"]]) for _, g in do_modelo.groupby("parte")]
        treinos = [indices for m, indices in recebidos if m == modelo]
        for treino, avaliado in zip(treinos, avaliados):
            assert treino.isdisjoint(avaliado) and len(treino | avaliado) == len(x)


def test_resumo_da_validacao_aninhada():
    real = [1, 1, 1, 1, 0, 0, 0, 0]
    linhas = [
        {"modelo": "knn", "repeticao": r, "registro": i, "real": v,
         "original": 0 if i == 0 else v, "otimizado": v}
        for r in (1, 2) for i, v in enumerate(real)
    ]
    resumo = validar_aninhado.resumir(pd.DataFrame(linhas), reamostragens=100)["knn"]
    assert resumo["original"]["recall"] == 0.75 and resumo["otimizado"]["recall"] == 1.0
    assert resumo["original"]["falsos_negativos_por_repeticao"] == [1, 1]
    assert resumo["diferenca"]["recall"]["diferenca"] == 0.25
    assert resumo["diferenca"]["recall"]["ic95"][0] >= 0


@pytest.mark.parametrize("modelo", list(ESPACOS))
def test_busca_aleatoria_respeita_o_orcamento(modelo, monkeypatch):
    avaliados = []

    def contar(modelo, individuo, *dados):
        avaliados.append(individuo)
        return avaliar_individuo(modelo, individuo, *dados)

    monkeypatch.setattr("genetico.busca_aleatoria.avaliar_individuo", contar)
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y, repeticoes=1)
    melhor, avaliacao = buscar(modelo, x, y, particoes, avaliacoes=12, semente=1)
    assert len(avaliados) == len(set(avaliados)) == 12
    assert INDIVIDUOS_ORIGINAIS[modelo] in avaliados
    assert all(individuo_valido(modelo, i) for i in avaliados)
    assert avaliacao.fitness == max(avaliar_individuo(modelo, i, x, y, particoes).fitness for i in avaliados)
