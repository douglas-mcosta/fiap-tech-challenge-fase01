"""Operadores genéticos: seleção, cruzamento e mutação.

Todos recebem o sorteador (`numpy.random.Generator`), para que a semente
determine o resultado por completo.
"""


def selecionar_por_torneio(populacao, fitness, sorteador, tamanho=3):
    """Sorteia `tamanho` indivíduos e devolve o de maior fitness."""
    competidores = sorteador.integers(len(populacao), size=tamanho)
    return populacao[max(competidores, key=lambda i: fitness[i])]


def cruzar(pai, mae, sorteador, probabilidade=0.9):
    """Cruzamento uniforme: cada gene vem de um dos pais, com chances iguais."""
    if sorteador.random() >= probabilidade:
        return pai, mae
    trocar = sorteador.random(len(pai)) < 0.5
    filho_1 = tuple(m if t else p for p, m, t in zip(pai, mae, trocar))
    filho_2 = tuple(p if t else m for p, m, t in zip(pai, mae, trocar))
    return filho_1, filho_2


def mutar(individuo, espaco, sorteador, taxa, intensidade=0.15):
    """Cada gene muda com probabilidade `taxa`, sempre dentro dos seus limites."""
    return tuple(
        gene.mutar(valor, sorteador, intensidade) if sorteador.random() < taxa else valor
        for gene, valor in zip(espaco, individuo)
    )
