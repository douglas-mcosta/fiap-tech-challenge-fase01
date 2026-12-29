"""Validação cruzada aninhada do procedimento completo de otimização.

    python src/validar_aninhado.py

Em cada divisão, o algoritmo genético só vê a parte de treino. O vencedor e o
modelo original são avaliados na parte que ficou de fora. Assim a medida não é
inflada pela própria escolha dos hiperparâmetros. Não altera o modelo recomendado.
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from comparar import METRICAS, REAMOSTRAGENS, intervalo, prever, sortear_reamostragens
from genetico.entrega import PASTA_DE_RESULTADOS
from genetico.espaco import ESPACOS, NOMES, como_individuo, criar_modelo, criar_modelo_original
from genetico.fitness import criar_particoes
from otimizar import criar_configuracao, executar, ler_configuracao
from train import carregar_dados

PARTES = 5
REPETICOES = 3
SEMENTE_EXTERNA = 2026


def validar(config, x, y, partes=PARTES, repeticoes=REPETICOES, nucleos=1):
    """Devolve uma linha por registro e repetição, e os vencedores de cada divisão."""
    externas = criar_particoes(x, y, partes=partes, repeticoes=repeticoes, semente=SEMENTE_EXTERNA)
    tarefas = []
    for divisao, (treino, _) in enumerate(externas):
        x_treino, y_treino = x.iloc[treino], y.iloc[treino]
        internas = criar_particoes(x_treino, y_treino)
        for modelo in ESPACOS:
            for experimento in config["experimentos"]:
                configuracao = criar_configuracao(config, experimento)
                for semente in config["sementes"]:
                    tarefas.append((divisao, modelo, (
                        modelo, experimento, semente, configuracao, x_treino, y_treino, internas
                    )))
    finais = Parallel(n_jobs=nucleos)(delayed(executar)(*argumentos) for *_, argumentos in tarefas)

    vencedores = {}
    for (divisao, modelo, _), (_, final) in zip(tarefas, finais):
        atual = vencedores.get((divisao, modelo))
        if atual is None or final["fitness"] > atual["fitness"]:
            vencedores[divisao, modelo] = final

    previsoes, escolhas = [], []
    for (divisao, modelo), final in vencedores.items():
        treino, avaliacao = externas[divisao]
        dados_de_treino = (x.iloc[treino], y.iloc[treino])
        genes = json.loads(final["genes"])
        otimizado = criar_modelo(modelo, como_individuo(modelo, genes))
        previsoes.append(pd.DataFrame({
            "modelo": modelo,
            "repeticao": divisao // partes + 1,
            "parte": divisao % partes + 1,
            "registro": avaliacao,
            "real": y.iloc[avaliacao].to_numpy(),
            "original": prever(*criar_modelo_original(modelo), dados_de_treino, x.iloc[avaliacao]),
            "otimizado": prever(*otimizado, dados_de_treino, x.iloc[avaliacao]),
        }))
        escolhas.append({
            "modelo": modelo, "repeticao": divisao // partes + 1, "parte": divisao % partes + 1,
            "fitness_interna": final["fitness"], **genes,
        })
    return pd.concat(previsoes, ignore_index=True), pd.DataFrame(escolhas)


def resumir(previsoes, reamostragens=REAMOSTRAGENS):
    """Métricas médias entre repetições; o intervalo reamostra registros."""
    resultado = {}
    for modelo, grupo in previsoes.groupby("modelo", sort=False):
        repeticoes = [g.sort_values("registro") for _, g in grupo.groupby("repeticao")]
        real = repeticoes[0]["real"].to_numpy()
        indices = sortear_reamostragens(real, reamostragens)
        medidas = {}
        for versao in ("original", "otimizado"):
            previstos = [r[versao].to_numpy() for r in repeticoes]
            medidas[versao] = {
                "falsos_negativos_por_repeticao": [int(((real == 1) & (p == 0)).sum()) for p in previstos],
                "falsos_positivos_por_repeticao": [int(((real == 0) & (p == 1)).sum()) for p in previstos],
            }
            for nome, metrica in METRICAS.items():
                pontual = np.mean([metrica(real, p) for p in previstos])
                amostras = np.array([np.mean([metrica(real[i], p[i]) for p in previstos]) for i in indices])
                medidas[versao][nome] = float(pontual)
                medidas[versao][f"{nome}_ic95"] = intervalo(amostras)
                medidas[versao][f"_{nome}"] = amostras
        medidas["diferenca"] = {
            nome: {
                "diferenca": medidas["otimizado"][nome] - medidas["original"][nome],
                "ic95": intervalo(medidas["otimizado"][f"_{nome}"] - medidas["original"][f"_{nome}"]),
            }
            for nome in METRICAS
        }
        for versao in ("original", "otimizado"):
            medidas[versao] = {k: v for k, v in medidas[versao].items() if not k.startswith("_")}
        resultado[modelo] = medidas
    return resultado


def desenhar(resultado, caminho):
    figura, eixo = plt.subplots(figsize=(9, 4))
    rotulos = {"recall": "Recall", "f1": "F1", "accuracy": "Accuracy"}
    cores = {"regressao_logistica": "#1b6ca8", "knn": "#d1761a"}
    linhas = [(modelo, metrica) for modelo in resultado for metrica in rotulos]
    for posicao, (modelo, metrica) in enumerate(reversed(linhas)):
        diferenca = resultado[modelo]["diferenca"][metrica]
        minimo, maximo = (100 * v for v in diferenca["ic95"])
        eixo.plot([minimo, maximo], [posicao, posicao], color=cores[modelo], linewidth=3)
        eixo.plot(100 * diferenca["diferenca"], posicao, "o", color=cores[modelo], markersize=9)
    eixo.axvline(0, color="#555555", linestyle="--")
    eixo.set_yticks(range(len(linhas)), [f"{NOMES[m]}: {rotulos[q]}" for m, q in reversed(linhas)])
    eixo.set(title="Validação aninhada: otimizado menos original, com intervalo de 95%",
             xlabel="Diferença em pontos percentuais (à direita do zero, o otimizado é melhor)")
    eixo.grid(axis="x", alpha=0.25)
    figura.tight_layout()
    caminho.parent.mkdir(parents=True, exist_ok=True)
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true")
    parser.add_argument("--saida", type=Path, default=PASTA_DE_RESULTADOS)
    parser.add_argument("--nucleos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    opcoes = parser.parse_args(argumentos)
    if opcoes.rapido and opcoes.saida.resolve() == PASTA_DE_RESULTADOS:
        parser.error("--rapido exige --saida, para não sobrescrever os resultados completos")

    x, y = carregar_dados()
    previsoes, escolhas = validar(
        ler_configuracao(opcoes.rapido), x, y,
        repeticoes=1 if opcoes.rapido else REPETICOES, nucleos=opcoes.nucleos,
    )
    resultado = resumir(previsoes)
    opcoes.saida.mkdir(parents=True, exist_ok=True)
    previsoes.to_csv(opcoes.saida / "validacao_aninhada_previsoes.csv", index=False)
    escolhas.to_csv(opcoes.saida / "validacao_aninhada_escolhas.csv", index=False)
    (opcoes.saida / "validacao_aninhada.json").write_text(
        json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    desenhar(resultado, opcoes.saida / "prints" / "3_validacoes_complementares" / "grafico_validacao_aninhada.png")
    print(json.dumps(resultado, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
