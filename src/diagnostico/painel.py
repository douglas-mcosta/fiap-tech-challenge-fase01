"""Cálculos do dashboard de resultados, sem depender do Streamlit."""

from collections import Counter
from dataclasses import dataclass
from statistics import median

import numpy as np
import pandas as pd

from src.diagnostico.rotulos import numero, porcentagem

LIMIARES = [round(v / 100, 2) for v in range(5, 96)]


@dataclass(frozen=True)
class Indicador:
    nome: str
    atual: str
    anterior: str
    situacao: str  # "Melhorou", "Piorou" ou "Igual"


def _situacao(atual, anterior, menor_e_melhor):
    if np.isclose(atual, anterior):
        return "Igual"
    return "Melhorou" if (atual < anterior) == menor_e_melhor else "Piorou"


def indicadores(comparacao):
    """Otimizado contra o original treinado com os mesmos registros."""
    antes, depois = comparacao["original_teste"], comparacao["otimizado_teste"]
    pares = [
        ("Recall", depois["recall"], antes["recall"], False, porcentagem),
        ("Malignos não detectados", depois["matriz_confusao"]["fn"], antes["matriz_confusao"]["fn"], True, str),
        ("Alarmes falsos", depois["matriz_confusao"]["fp"], antes["matriz_confusao"]["fp"], True, str),
        ("Acurácia", depois["accuracy"], antes["accuracy"], False, porcentagem),
    ]
    return [
        Indicador(nome, formato(atual), formato(anterior), _situacao(atual, anterior, menor_e_melhor))
        for nome, atual, anterior, menor_e_melhor, formato in pares
    ]


def contar_erros(probabilidades, reais, limiar):
    """(malignos não detectados, alarmes falsos) para um limiar."""
    malignos, previstos = np.asarray(reais, dtype=bool), np.asarray(probabilidades) >= limiar
    return int((malignos & ~previstos).sum()), int((~malignos & previstos).sum())


def curva_do_limiar(probabilidades, reais):
    erros = [contar_erros(probabilidades, reais, limiar) for limiar in LIMIARES]
    return pd.DataFrame({
        "limiar": LIMIARES,
        "nao_detectados": [e[0] for e in erros],
        "alarmes_falsos": [e[1] for e in erros],
    })


def evolucao(historico, modelo):
    """Média, mínimo e máximo da melhor fitness entre as sementes, por experimento e geração."""
    dados = historico[historico["modelo"] == modelo]
    partes = []
    for experimento, grupo in dados.groupby("experimento"):
        curvas = grupo.pivot(index="geracao", columns="semente", values="melhor_fitness")
        # Quem parou antes mantém o último valor até o fim do gráfico.
        curvas = curvas.reindex(range(dados["geracao"].max() + 1)).ffill()
        partes.append(pd.DataFrame({
            "experimento": experimento,
            "geracao": curvas.index,
            "media": curvas.mean(axis=1).to_numpy(),
            "minimo": curvas.min(axis=1).to_numpy(),
            "maximo": curvas.max(axis=1).to_numpy(),
        }))
    return pd.concat(partes, ignore_index=True)


def origem_da_explicacao(evento):
    if not evento.get("success"):
        return "Texto padrão: falha da OpenAI"
    return "Texto padrão: sem chave" if evento.get("llm_model") == "fallback-template" else "OpenAI"


def resumir_uso(eventos):
    previsoes = [e for e in eventos if e.get("event_type") == "model_inference"]
    explicacoes = [e for e in eventos if e.get("event_type") == "llm_interpretation"]
    tempos = [e["latency_ms"] for e in previsoes if isinstance(e.get("latency_ms"), (int, float))]
    origens = Counter(origem_da_explicacao(e) for e in explicacoes)
    return {
        "previsoes": len(previsoes),
        "tempo_tipico": f"{numero(median(tempos), 1)} ms" if tempos else "sem dados",
        "explicacoes": len(explicacoes),
        "falhas": origens["Texto padrão: falha da OpenAI"],
        "origens": origens,
        "classes": Counter(
            (str(e.get("model_name", "")).removesuffix("_optimized"), e.get("prediction_label")) for e in previsoes
        ),
    }
