"""Os três resultados de um paciente: real, original e otimizado."""

from dataclasses import dataclass

import joblib

from src.baseline.data_loader import RAIZ_PROJETO
from src.genetico.predicao import predict_with_threshold

LIMIAR_ORIGINAL = 0.5
NOMES = {"logistic_regression": "Regressão Logística", "knn": "KNN"}

# Na ordem em que aparecem no app: primeiro as situações que mais ensinam.
SITUACOES = {
    (True, False, True): "Maligno que só o otimizado detectou",
    (True, True, False): "Maligno que só o original detectou",
    (True, False, False): "Maligno que os dois erraram",
    (False, False, True): "Alarme falso só do otimizado",
    (False, True, False): "Alarme falso só do original",
    (False, True, True): "Alarme falso dos dois",
    (True, True, True): "Maligno que os dois acertaram",
    (False, False, False): "Benigno que os dois acertaram",
}
RESUMOS = {
    (True, False, True): "O otimizado identificou um caso maligno que o original não detectou.",
    (True, True, False): "O original identificou um caso maligno que o otimizado não detectou.",
    (True, False, False): "Atenção: os dois modelos deixaram passar um caso maligno.",
    (False, False, True): "O otimizado deu um alarme falso que o original não deu.",
    (False, True, False): "O original deu um alarme falso que o otimizado evitou.",
    (False, True, True): "Os dois modelos deram um alarme falso em um caso benigno.",
    (True, True, True): "Os dois modelos identificaram o caso maligno.",
    (False, False, False): "Os dois modelos identificaram o caso benigno.",
}


@dataclass(frozen=True)
class Resultado:
    maligno: bool
    probabilidade: float
    limiar: float
    acertou: bool | None  # None quando o diagnóstico real não é conhecido


@dataclass(frozen=True)
class Caso:
    real: bool | None
    original: Resultado
    otimizado: Resultado

    @property
    def chave(self):
        return self.real, self.original.maligno, self.otimizado.maligno

    @property
    def situacao(self):
        return SITUACOES.get(self.chave, "Diagnóstico real não informado")


def classe(maligno):
    return "Não informado" if maligno is None else "Maligno" if maligno else "Benigno"


def carregar_modelos(raiz=RAIZ_PROJETO):
    """Modelo -> pipelines, limiares e métricas de cada versão."""
    modelos = {}
    for nome in NOMES:
        artefato = joblib.load(raiz / "models" / "optimized" / f"{nome}_optimized.joblib")
        modelos[nome] = {
            "original": (joblib.load(raiz / "models" / "baseline" / f"{nome}.joblib"), LIMIAR_ORIGINAL),
            "otimizado": (artefato["pipeline"], artefato["threshold"]),
            "metricas": artefato["test_metrics"],
        }
    return modelos


def avaliar(caracteristicas, modelo, reais=None):
    """Devolve um `Caso` por linha. `modelo` é um item de `carregar_modelos()`."""
    reais = [None] * len(caracteristicas) if reais is None else list(reais)
    versoes = {}
    for versao in ("original", "otimizado"):
        pipeline, limiar = modelo[versao]
        previstos, probabilidades = predict_with_threshold(pipeline, caracteristicas, limiar)
        versoes[versao] = [
            Resultado(bool(p), float(prob), float(limiar), None if real is None else bool(p) == real)
            for p, prob, real in zip(previstos, probabilidades, reais)
        ]
    return [Caso(*trio) for trio in zip(reais, versoes["original"], versoes["otimizado"])]


def resumir(caso):
    if caso.real is not None:
        return RESUMOS[caso.chave]
    if caso.original.maligno == caso.otimizado.maligno:
        return f"Os dois modelos indicam caso {classe(caso.otimizado.maligno).lower()}."
    return (
        f"Os modelos discordam: o original indica {classe(caso.original.maligno).lower()}, "
        f"e o otimizado, {classe(caso.otimizado.maligno).lower()}."
    )


def agrupar_por_situacao(casos):
    """Situação -> posições dos pacientes, só com as situações que existem."""
    grupos = {nome: [] for nome in SITUACOES.values()}
    for posicao, caso in enumerate(casos):
        grupos[caso.situacao].append(posicao)
    return {nome: posicoes for nome, posicoes in grupos.items() if posicoes}
