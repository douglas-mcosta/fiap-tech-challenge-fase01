import numpy as np
import pytest

from genetico.espaco import ESPACOS, INDIVIDUOS_ORIGINAIS, criar_modelo, individuo_valido
from genetico.operadores import cruzar, mutar, selecionar_por_torneio

MODELOS = list(ESPACOS)


def sortear(modelo, sorteador):
    return tuple(gene.sortear(sorteador) for gene in ESPACOS[modelo])


@pytest.mark.parametrize("modelo", MODELOS)
def test_individuos_respeitam_tipos_e_limites(modelo):
    sorteador = np.random.default_rng(0)
    for _ in range(2000):
        pai, mae = sortear(modelo, sorteador), sortear(modelo, sorteador)
        assert individuo_valido(modelo, pai)
        for filho in cruzar(pai, mae, sorteador):
            # Intensidade exagerada para forçar valores além dos limites.
            mutado = mutar(filho, ESPACOS[modelo], sorteador, taxa=1.0, intensidade=2.0)
            assert individuo_valido(modelo, filho) and individuo_valido(modelo, mutado)


@pytest.mark.parametrize("modelo", MODELOS)
def test_cruzamento_so_usa_genes_dos_pais(modelo):
    sorteador = np.random.default_rng(1)
    for _ in range(200):
        pai, mae = sortear(modelo, sorteador), sortear(modelo, sorteador)
        filho_1, filho_2 = cruzar(pai, mae, sorteador)
        for p, m, a, b in zip(pai, mae, filho_1, filho_2):
            assert (a, b) in ((p, m), (m, p))


def test_taxa_de_mutacao_controla_a_mudanca():
    sorteador = np.random.default_rng(2)
    espaco, original = ESPACOS["knn"], INDIVIDUOS_ORIGINAIS["knn"]
    assert mutar(original, espaco, sorteador, taxa=0.0) == original
    mudancas = np.mean([
        [a != b for a, b in zip(mutar(original, espaco, sorteador, taxa=0.3), original)]
        for _ in range(3000)
    ])
    assert 0.25 < mudancas < 0.32


def test_torneio_favorece_os_melhores():
    sorteador = np.random.default_rng(3)
    populacao, fitness = ["ruim", "medio", "bom"], [0.1, 0.5, 0.9]
    vencedores = [selecionar_por_torneio(populacao, fitness, sorteador) for _ in range(1000)]
    assert vencedores.count("bom") > vencedores.count("medio") > vencedores.count("ruim") > 0


@pytest.mark.parametrize("modelo", MODELOS)
def test_configuracao_original_e_um_individuo_valido(modelo):
    assert individuo_valido(modelo, INDIVIDUOS_ORIGINAIS[modelo])
    _, limiar = criar_modelo(modelo, INDIVIDUOS_ORIGINAIS[modelo])
    assert limiar == 0.5
