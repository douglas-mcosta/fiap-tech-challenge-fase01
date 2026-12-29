"""Compara os modelos originais e otimizados no conjunto de teste da Fase 1.

    python src/comparar.py

Deve rodar só no final: nada aqui pode influenciar a escolha dos hiperparâmetros.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from genetico.dados import dados_de_desenvolvimento, dados_de_teste, dados_de_treino_da_fase1
from genetico.entrega import PASTA_DE_RESULTADOS, criar_modelo_otimizado
from genetico.espaco import ESPACOS, NOMES, criar_modelo_original

METRICAS = {"accuracy": accuracy_score, "recall": recall_score, "f1": f1_score}
REAMOSTRAGENS = 2000


def prever(pipeline, limiar, treino, x_teste):
    pipeline.fit(*treino)
    return (pipeline.predict_proba(x_teste)[:, 1] >= limiar).astype(int)


def sortear_reamostragens(y, quantidade=REAMOSTRAGENS, semente=42):
    """Índices com reposição, mantendo o número de casos de cada classe."""
    sorteador = np.random.default_rng(semente)
    grupos = [np.flatnonzero(y == classe) for classe in (0, 1)]
    return [
        np.concatenate([sorteador.choice(g, size=len(g), replace=True) for g in grupos])
        for _ in range(quantidade)
    ]


def intervalo(valores):
    inferior, superior = np.percentile(valores, [2.5, 97.5])
    return [float(inferior), float(superior)]


def medir(y, previsto, reamostragens):
    vn, fp, fn, vp = confusion_matrix(y, previsto, labels=[0, 1]).ravel()
    resultado = {"vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)}
    for nome, metrica in METRICAS.items():
        resultado[nome] = float(metrica(y, previsto))
        resultado[f"{nome}_ic95"] = intervalo([metrica(y[i], previsto[i]) for i in reamostragens])
    return resultado


def medir_diferenca(y, original, otimizado, reamostragens):
    """Otimizado menos original, sempre nas mesmas reamostragens."""
    return {
        nome: {
            "diferenca": float(metrica(y, otimizado) - metrica(y, original)),
            "ic95": intervalo([metrica(y[i], otimizado[i]) - metrica(y[i], original[i]) for i in reamostragens]),
        }
        for nome, metrica in METRICAS.items()
    }


def comparar(pasta):
    desenvolvimento = dados_de_desenvolvimento()
    x_teste, y_teste = dados_de_teste()
    y = y_teste.to_numpy()
    reamostragens = sortear_reamostragens(y)

    resultado = {}
    for modelo in ESPACOS:
        original = prever(*criar_modelo_original(modelo), desenvolvimento, x_teste)
        otimizado = prever(*criar_modelo_otimizado(modelo, pasta), desenvolvimento, x_teste)
        entregue = prever(*criar_modelo_original(modelo), dados_de_treino_da_fase1(), x_teste)
        resultado[modelo] = {
            "original": medir(y, original, reamostragens),
            "otimizado": medir(y, otimizado, reamostragens),
            "referencia_fase1": medir(y, entregue, reamostragens),
            "diferenca": medir_diferenca(y, original, otimizado, reamostragens),
            "previsoes_diferentes": int((original != otimizado).sum()),
        }
    return resultado


def como_tabela(resultado):
    rotulos = {
        "referencia_fase1": "Entregue na Fase 1 (341 de treino)",
        "original": "Original (455 de treino)",
        "otimizado": "Otimizado (455 de treino)",
    }
    linhas = []
    for modelo, versoes in resultado.items():
        for versao, rotulo in rotulos.items():
            m = versoes[versao]
            linha = {"modelo": NOMES[modelo], "versao": rotulo}
            for nome in METRICAS:
                linha[nome] = round(m[nome], 4)
                linha[f"{nome}_ic95_min"], linha[f"{nome}_ic95_max"] = (round(v, 4) for v in m[f"{nome}_ic95"])
            linhas.append({**linha, "falsos_negativos": m["fn"], "falsos_positivos": m["fp"]})
    return pd.DataFrame(linhas)


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pasta", type=Path, default=PASTA_DE_RESULTADOS)
    pasta = parser.parse_args(argumentos).pasta

    resultado = comparar(pasta)
    (pasta / "comparacao.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tabela = como_tabela(resultado)
    tabela.to_csv(pasta / "comparacao.csv", index=False)
    print(tabela.to_string(index=False))


if __name__ == "__main__":
    main()
