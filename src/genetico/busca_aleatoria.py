"""Busca aleatória, usada como referência para o algoritmo genético."""

import numpy as np

from genetico.espaco import ESPACOS, INDIVIDUOS_ORIGINAIS
from genetico.fitness import avaliar_individuo


def buscar(modelo, x, y, particoes, avaliacoes, semente):
    """Avalia `avaliacoes` indivíduos distintos e devolve (melhor, avaliação).

    Inclui a configuração original, como a população inicial do algoritmo.
    """
    sorteador = np.random.default_rng(semente)
    sorteados = {INDIVIDUOS_ORIGINAIS[modelo]: None}  # dicionário: sem repetição e em ordem
    while len(sorteados) < avaliacoes:
        sorteados[tuple(gene.sortear(sorteador) for gene in ESPACOS[modelo])] = None
    resultados = {i: avaliar_individuo(modelo, i, x, y, particoes) for i in sorteados}
    melhor = max(resultados, key=lambda i: resultados[i].fitness)
    return melhor, resultados[melhor]
