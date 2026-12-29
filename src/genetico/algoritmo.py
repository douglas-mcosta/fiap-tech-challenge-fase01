"""Laço do algoritmo genético: gerações, elitismo, parada antecipada e cache."""

import time
from dataclasses import dataclass

import numpy as np
from joblib import Parallel, delayed

from genetico.espaco import ESPACOS, INDIVIDUOS_ORIGINAIS
from genetico.fitness import Avaliacao, avaliar_individuo
from genetico.operadores import cruzar, mutar, selecionar_por_torneio


@dataclass(frozen=True)
class Configuracao:
    populacao: int = 20
    taxa_de_mutacao: float = 0.10
    geracoes: int = 130
    paciencia: int = 5  # gerações seguidas sem melhora antes de parar
    elite: int = 2


@dataclass(frozen=True)
class Estado:
    """Retrato de uma geração. A geração 0 é a população inicial."""

    geracao: int
    populacao: tuple
    avaliacoes: tuple
    melhor: tuple
    avaliacao_do_melhor: Avaliacao
    fitness_media: float
    diversidade: float  # proporção de indivíduos distintos
    avaliacoes_feitas: int  # total acumulado, sem contar repetidos
    segundos: float


def _proxima_populacao(populacao, fitness, espaco, configuracao, sorteador):
    ordem = sorted(range(len(populacao)), key=lambda i: fitness[i], reverse=True)
    nova = [populacao[i] for i in ordem[: configuracao.elite]]
    while len(nova) < configuracao.populacao:
        pai = selecionar_por_torneio(populacao, fitness, sorteador)
        mae = selecionar_por_torneio(populacao, fitness, sorteador)
        for filho in cruzar(pai, mae, sorteador):
            if len(nova) < configuracao.populacao:
                nova.append(mutar(filho, espaco, sorteador, configuracao.taxa_de_mutacao))
    return nova


def evoluir(modelo, x, y, particoes, configuracao, semente, nucleos=1):
    """Gera um `Estado` por geração.

    Os sorteios ocorrem só neste processo; os núcleos extras apenas avaliam
    indivíduos. Por isso o resultado depende da semente, não do paralelismo.
    """
    espaco = ESPACOS[modelo]
    sorteador = np.random.default_rng(semente)
    populacao = [INDIVIDUOS_ORIGINAIS[modelo]] + [
        tuple(gene.sortear(sorteador) for gene in espaco) for _ in range(configuracao.populacao - 1)
    ]
    cache = {}
    melhor, sem_melhora = None, 0

    with Parallel(n_jobs=nucleos) as paralelo:
        for geracao in range(configuracao.geracoes + 1):
            inicio = time.perf_counter()
            novos = [i for i in dict.fromkeys(populacao) if i not in cache]
            resultados = paralelo(
                delayed(avaliar_individuo)(modelo, individuo, x, y, particoes) for individuo in novos
            )
            cache.update(zip(novos, resultados))

            avaliacoes = tuple(cache[i] for i in populacao)
            fitness = [a.fitness for a in avaliacoes]
            candidato = populacao[int(np.argmax(fitness))]
            if melhor is None or cache[candidato].fitness > cache[melhor].fitness:
                melhor, sem_melhora = candidato, 0
            else:
                sem_melhora += 1

            yield Estado(
                geracao=geracao,
                populacao=tuple(populacao),
                avaliacoes=avaliacoes,
                melhor=melhor,
                avaliacao_do_melhor=cache[melhor],
                fitness_media=float(np.mean(fitness)),
                diversidade=len(set(populacao)) / len(populacao),
                avaliacoes_feitas=len(cache),
                segundos=time.perf_counter() - inicio,
            )
            if sem_melhora >= configuracao.paciencia:
                return
            populacao = _proxima_populacao(populacao, fitness, espaco, configuracao, sorteador)
