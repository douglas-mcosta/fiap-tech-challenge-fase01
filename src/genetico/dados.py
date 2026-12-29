"""Mesma divisão dos dados da Fase 1, com desenvolvimento e teste separados.

O algoritmo genético só pode usar `dados_de_desenvolvimento`. O conjunto de
teste é reservado para a comparação final (src/comparar.py).
"""

from sklearn.model_selection import train_test_split

from train import carregar_dados

SEMENTE_DA_DIVISAO = 42


def _dividir():
    x, y = carregar_dados()
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEMENTE_DA_DIVISAO)


def dados_de_desenvolvimento():
    """455 registros: treino + validação da Fase 1."""
    x_desenvolvimento, _, y_desenvolvimento, _ = _dividir()
    return x_desenvolvimento, y_desenvolvimento


def dados_de_teste():
    """114 registros, os mesmos do teste da Fase 1."""
    _, x_teste, _, y_teste = _dividir()
    return x_teste, y_teste


def dados_de_treino_da_fase1():
    """341 registros usados para treinar os modelos entregues na Fase 1."""
    x, y = dados_de_desenvolvimento()
    x_treino, _, y_treino, _ = train_test_split(
        x, y, test_size=0.25, stratify=y, random_state=SEMENTE_DA_DIVISAO
    )
    return x_treino, y_treino
