"""Genes de cada modelo, seus limites e a conversão de indivíduo em modelo.

Um indivíduo é uma tupla com um valor por gene, na ordem de `ESPACOS[modelo]`.
"""

import math
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

LIMIAR_PADRAO = 0.5


@dataclass(frozen=True)
class GeneReal:
    nome: str
    minimo: float
    maximo: float
    log: bool = False
    casas: int = 2  # casas decimais ou, na escala log, algarismos significativos

    def _para_escala(self, valor):
        return math.log10(valor) if self.log else valor

    def ajustar(self, valor):
        """Arredonda e traz o valor para dentro dos limites."""
        valor = float(f"{valor:.{self.casas}g}") if self.log else round(float(valor), self.casas)
        return min(max(valor, self.minimo), self.maximo)

    def _da_escala(self, valor):
        return self.ajustar(10**valor if self.log else valor)

    def sortear(self, sorteador):
        return self._da_escala(
            sorteador.uniform(self._para_escala(self.minimo), self._para_escala(self.maximo))
        )

    def mutar(self, valor, sorteador, intensidade):
        amplitude = self._para_escala(self.maximo) - self._para_escala(self.minimo)
        return self._da_escala(self._para_escala(valor) + sorteador.normal(0, intensidade * amplitude))

    def valido(self, valor):
        return isinstance(valor, float) and self.minimo <= valor <= self.maximo


@dataclass(frozen=True)
class GeneInteiro:
    nome: str
    minimo: int
    maximo: int

    def sortear(self, sorteador):
        return int(sorteador.integers(self.minimo, self.maximo + 1))

    def mutar(self, valor, sorteador, intensidade):
        passo = round(sorteador.normal(0, intensidade * (self.maximo - self.minimo)))
        if passo == 0:  # sem isto, a mutação de genes de faixa curta quase nunca mudaria o valor
            passo = 1 if sorteador.random() < 0.5 else -1
        return min(max(valor + passo, self.minimo), self.maximo)

    def valido(self, valor):
        return type(valor) is int and self.minimo <= valor <= self.maximo


@dataclass(frozen=True)
class GeneCategorico:
    nome: str
    opcoes: tuple

    def sortear(self, sorteador):
        return self.opcoes[int(sorteador.integers(len(self.opcoes)))]

    def mutar(self, valor, sorteador, intensidade):
        outras = [opcao for opcao in self.opcoes if opcao != valor]
        return outras[int(sorteador.integers(len(outras)))]

    def valido(self, valor):
        return valor in self.opcoes


GENE_LIMIAR = GeneReal("limiar", 0.20, 0.80)

ESPACOS = {
    "regressao_logistica": (
        GeneReal("C", 0.001, 100.0, log=True, casas=3),
        GeneCategorico("penalty", ("l1", "l2")),
        GeneCategorico("class_weight", (None, "balanced")),
        GENE_LIMIAR,
    ),
    "knn": (
        GeneInteiro("n_neighbors", 1, 31),
        GeneCategorico("weights", ("uniform", "distance")),
        GeneInteiro("p", 1, 3),
        GENE_LIMIAR,
    ),
}

# Configuração da Fase 1 escrita como indivíduo; entra na população inicial.
INDIVIDUOS_ORIGINAIS = {
    "regressao_logistica": (1.0, "l2", None, LIMIAR_PADRAO),
    "knn": (5, "uniform", 2, LIMIAR_PADRAO),
}

NOMES = {"regressao_logistica": "Regressão Logística", "knn": "KNN"}


def como_dicionario(modelo, individuo):
    return {gene.nome: valor for gene, valor in zip(ESPACOS[modelo], individuo)}


def como_individuo(modelo, genes):
    return tuple(genes[gene.nome] for gene in ESPACOS[modelo])


def individuo_valido(modelo, individuo):
    espaco = ESPACOS[modelo]
    return len(individuo) == len(espaco) and all(g.valido(v) for g, v in zip(espaco, individuo))


def _pipeline(classificador):
    return Pipeline([("padronizacao", StandardScaler()), ("modelo", classificador)])


def criar_modelo(modelo, individuo):
    """Devolve (pipeline ainda não treinado, limiar de decisão)."""
    parametros = como_dicionario(modelo, individuo)
    limiar = parametros.pop("limiar")
    if modelo == "regressao_logistica":
        # liblinear aceita l1 e l2; o lbfgs da Fase 1 só aceita l2.
        classificador = LogisticRegression(
            solver="liblinear", max_iter=1000, random_state=42, **parametros
        )
    else:
        classificador = KNeighborsClassifier(**parametros)
    return _pipeline(classificador), limiar


def criar_modelo_original(modelo):
    """Modelo exatamente como na Fase 1 (src/train.py)."""
    if modelo == "regressao_logistica":
        classificador = LogisticRegression(max_iter=1000, random_state=42)
    else:
        classificador = KNeighborsClassifier(n_neighbors=5)
    return _pipeline(classificador), LIMIAR_PADRAO
