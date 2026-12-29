"""Fitness: 0,5 x recall + 0,5 x F1 da classe maligna, em validação cruzada."""

from typing import NamedTuple

import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import RepeatedStratifiedKFold

from genetico.espaco import criar_modelo

PESO_DO_RECALL = 0.5
PESO_DO_F1 = 0.5


class Avaliacao(NamedTuple):
    fitness: float
    recall: float
    f1: float


def criar_particoes(x, y, partes=5, repeticoes=3, semente=42):
    """Partições fixas: todos os indivíduos são avaliados nos mesmos dados."""
    divisor = RepeatedStratifiedKFold(n_splits=partes, n_repeats=repeticoes, random_state=semente)
    return list(divisor.split(x, y))


def avaliar_modelo(pipeline, limiar, x, y, particoes):
    recalls, f1s = [], []
    for treino, validacao in particoes:
        # O pipeline inteiro é reajustado: a padronização não vê a validação.
        pipeline.fit(x.iloc[treino], y.iloc[treino])
        previsto = (pipeline.predict_proba(x.iloc[validacao])[:, 1] >= limiar).astype(int)
        recalls.append(recall_score(y.iloc[validacao], previsto, zero_division=0))
        f1s.append(f1_score(y.iloc[validacao], previsto, zero_division=0))
    recall, f1 = float(np.mean(recalls)), float(np.mean(f1s))
    return Avaliacao(PESO_DO_RECALL * recall + PESO_DO_F1 * f1, recall, f1)


def avaliar_individuo(modelo, individuo, x, y, particoes):
    pipeline, limiar = criar_modelo(modelo, individuo)
    return avaliar_modelo(pipeline, limiar, x, y, particoes)
