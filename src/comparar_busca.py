"""Compara o algoritmo genético com uma busca aleatória de mesmo custo.

    python src/comparar_busca.py

Usa só os registros de desenvolvimento. Não altera o modelo recomendado.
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

from comparar import intervalo
from genetico.busca_aleatoria import buscar
from genetico.dados import dados_de_desenvolvimento
from genetico.entrega import PASTA_DE_RESULTADOS
from genetico.espaco import ESPACOS, NOMES
from genetico.fitness import criar_particoes
from otimizar import criar_configuracao, executar, ler_configuracao

SEMENTES = 20
# Sementes próprias: a busca não repete o sorteio da população inicial do algoritmo.
DESLOCAMENTO_DA_SEMENTE = 100_000


def comparar_execucao(modelo, experimento, semente, configuracao, x, y, particoes):
    _, genetico = executar(modelo, experimento, semente, configuracao, x, y, particoes)
    semente_da_busca = DESLOCAMENTO_DA_SEMENTE + 100 * semente + ord(experimento)
    _, aleatoria = buscar(modelo, x, y, particoes, genetico["avaliacoes"], semente_da_busca)
    return {
        "modelo": modelo,
        "experimento": experimento,
        "semente": semente,
        "avaliacoes": genetico["avaliacoes"],
        "fitness_genetico": genetico["fitness"],
        "fitness_aleatoria": aleatoria.fitness,
    }


def resumir(execucoes, reamostragens=2000):
    sorteador = np.random.default_rng(42)
    resumo = []
    for (modelo, experimento), grupo in execucoes.groupby(["modelo", "experimento"], sort=False):
        diferenca = (grupo["fitness_genetico"] - grupo["fitness_aleatoria"]).to_numpy()
        medias = [sorteador.choice(diferenca, len(diferenca)).mean() for _ in range(reamostragens)]
        empate = np.isclose(diferenca, 0, atol=1e-12)
        resumo.append({
            "modelo": modelo,
            "experimento": experimento,
            "avaliacoes_media": float(grupo["avaliacoes"].mean()),
            "genetico_media": float(grupo["fitness_genetico"].mean()),
            "genetico_desvio": float(grupo["fitness_genetico"].std()),
            "aleatoria_media": float(grupo["fitness_aleatoria"].mean()),
            "aleatoria_desvio": float(grupo["fitness_aleatoria"].std()),
            "diferenca_media": float(diferenca.mean()),
            "diferenca_ic95": intervalo(medias),
            "genetico_vence": int(((diferenca > 0) & ~empate).sum()),
            "empates": int(empate.sum()),
            "aleatoria_vence": int(((diferenca < 0) & ~empate).sum()),
        })
    return resumo


def desenhar(execucoes, caminho):
    figura, eixos = plt.subplots(1, len(ESPACOS), figsize=(11, 4.6))
    cores = {"fitness_genetico": "#1b6ca8", "fitness_aleatoria": "#d1761a"}
    for eixo, modelo in zip(eixos, ESPACOS):
        dados = execucoes[execucoes["modelo"] == modelo]
        experimentos = list(dict.fromkeys(dados["experimento"]))
        for deslocamento, (coluna, rotulo) in zip(
            (-0.18, 0.18), (("fitness_genetico", "Algoritmo genético"), ("fitness_aleatoria", "Busca aleatória"))
        ):
            for i, experimento in enumerate(experimentos):
                valores = dados.loc[dados["experimento"] == experimento, coluna]
                espalhar = np.linspace(-0.09, 0.09, len(valores))
                eixo.scatter(i + deslocamento + espalhar, valores, s=16, alpha=0.5, color=cores[coluna],
                             label=rotulo if i == 0 else None)
                eixo.hlines(valores.mean(), i + deslocamento - 0.14, i + deslocamento + 0.14,
                            color=cores[coluna], linewidth=3)
        eixo.set_xticks(range(len(experimentos)), [f"Experimento {e}" for e in experimentos])
        eixo.set(title=NOMES[modelo], ylabel="Melhor fitness (validação cruzada)")
        eixo.grid(axis="y", alpha=0.25)
    figura.suptitle("Mesmo número de avaliações: cada ponto é uma semente, o traço é a média")
    figura.legend(*eixos[0].get_legend_handles_labels(), loc="lower center", ncols=2)
    figura.tight_layout(rect=(0, 0.06, 1, 1))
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

    config = ler_configuracao(opcoes.rapido)
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    execucoes = pd.DataFrame(Parallel(n_jobs=opcoes.nucleos)(
        delayed(comparar_execucao)(m, e, s, criar_configuracao(config, e), x, y, particoes)
        for m in ESPACOS
        for e in config["experimentos"]
        for s in range(1, (2 if opcoes.rapido else SEMENTES) + 1)
    ))
    resumo = resumir(execucoes)
    opcoes.saida.mkdir(parents=True, exist_ok=True)
    execucoes.to_csv(opcoes.saida / "busca_aleatoria.csv", index=False)
    (opcoes.saida / "busca_aleatoria.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    desenhar(execucoes, opcoes.saida / "prints" / "3_validacoes_complementares" / "grafico_busca_aleatoria.png")
    print(pd.DataFrame(resumo).round(5).to_string(index=False))


if __name__ == "__main__":
    main()
