"""Ponto de entrada para o restante do grupo.

    from genetico.entrega import criar_modelo_otimizado

    modelo, limiar = criar_modelo_otimizado()
    modelo.fit(x, y)
    maligno = modelo.predict_proba(x_novo)[:, 1] >= limiar

Atenção: `modelo.predict()` usa sempre 0,5 e ignora o limiar otimizado.
"""

import json
from pathlib import Path

from genetico.espaco import como_individuo, criar_modelo

PASTA_DE_RESULTADOS = Path(__file__).resolve().parents[2] / "experimentos" / "genetico"


def ler_melhores(pasta=PASTA_DE_RESULTADOS):
    return json.loads((Path(pasta) / "melhores.json").read_text(encoding="utf-8"))


def criar_modelo_otimizado(nome=None, pasta=PASTA_DE_RESULTADOS):
    """Devolve (pipeline ainda não treinado, limiar de decisão).

    `nome` pode ser "regressao_logistica" ou "knn". Sem nome, usa o modelo
    recomendado: o de maior fitness na validação cruzada.
    """
    melhores = ler_melhores(pasta)
    nome = nome or melhores["recomendado"]
    if nome not in melhores["modelos"]:
        raise ValueError(f"Modelo desconhecido: {nome!r}. Opções: {', '.join(melhores['modelos'])}")
    return criar_modelo(nome, como_individuo(nome, melhores["modelos"][nome]["genes"]))
