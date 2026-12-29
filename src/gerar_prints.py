"""Gera os prints da janela e os gráficos usados no relatório.

    python src/gerar_prints.py

Repete algumas execuções dos experimentos já salvos e grava a tela em momentos
escolhidos. Saída: experimentos/genetico/prints/.
"""

import os
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import Parallel, delayed

from genetico.algoritmo import evoluir
from genetico.dados import dados_de_desenvolvimento
from genetico.entrega import PASTA_DE_RESULTADOS, ler_melhores
from genetico.espaco import ESPACOS, NOMES, criar_modelo_original
from genetico.fitness import avaliar_modelo, criar_particoes
from otimizar import criar_configuracao, ler_configuracao

PASTA_DO_TESTE_LONGO = PASTA_DE_RESULTADOS / "teste_longo"
PASTA_DOS_PRINTS = PASTA_DE_RESULTADOS / "prints"


def escolher_execucoes(pasta, com_mais_tardias):
    """A execução vencedora de cada modelo e, se pedido, a de melhora mais tardia."""
    execucoes = pd.read_csv(pasta / "execucoes.csv")
    melhores = ler_melhores(pasta)["modelos"]
    escolhidas = []
    for modelo in ESPACOS:
        vencedora = melhores[modelo]
        escolhidas.append((modelo, vencedora["experimento"], vencedora["semente"], "vencedora"))
        if com_mais_tardias:
            do_modelo = execucoes[execucoes["modelo"] == modelo]
            tardia = do_modelo.loc[do_modelo["geracao_do_melhor"].idxmax()]
            escolhidas.append((modelo, tardia["experimento"], int(tardia["semente"]), "melhora_mais_tardia"))
    return escolhidas


def fotografar(pasta_dos_resultados, subpasta, rotulo, execucao):
    """Repete a execução e salva o início, a última melhora e o fim."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"  # desenha a mesma janela, sem abri-la
    from genetico.tela import Tela

    modelo, experimento, semente, motivo = execucao
    configuracao = criar_configuracao(
        ler_configuracao(caminho=pasta_dos_resultados / "config.json"), experimento
    )
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    original = avaliar_modelo(*criar_modelo_original(modelo), x, y, particoes)
    estados = list(evoluir(modelo, x, y, particoes, configuracao, semente))

    final = estados[-1].avaliacao_do_melhor.fitness
    ultima_melhora = next(e.geracao for e in estados if e.avaliacao_do_melhor.fitness == final)
    titulo = f"{NOMES[modelo]} · experimento {experimento} · semente {semente} · {rotulo}"
    tela = Tela(modelo, titulo, original.fitness, configuracao.geracoes)
    momentos = {"1_inicio": 0, "2_ultima_melhora": ultima_melhora, "3_fim": estados[-1].geracao}
    linhas = []
    for momento, geracao in momentos.items():
        tela.desenhar(estados[: geracao + 1], terminou=geracao == estados[-1].geracao)
        nome = f"{modelo}_{motivo}_{momento}_geracao_{geracao}"
        tela.salvar(PASTA_DOS_PRINTS / subpasta, nome)
        linhas.append(f"{subpasta}/{nome}.png")
    tela.fechar()
    return linhas, (modelo, experimento, semente, ultima_melhora, estados[-1].geracao, final)


def desenhar_fim_da_melhora(execucoes, limite, caminho):
    """Quantas execuções do teste longo já tinham parado de melhorar em cada geração."""
    figura, eixo = plt.subplots(figsize=(9, 4.8))
    cores = {"regressao_logistica": "#1b6ca8", "knn": "#d1761a"}
    for modelo, grupo in execucoes.groupby("modelo", sort=False):
        geracoes = sorted(grupo["geracao_do_melhor"])
        parcelas = [100 * (i + 1) / len(geracoes) for i in range(len(geracoes))]
        eixo.step([0, *geracoes, limite + 20], [0, *parcelas, 100], where="post",
                  color=cores[modelo], linewidth=2, label=NOMES[modelo])
    ultima = int(execucoes["geracao_do_melhor"].max())
    eixo.axvline(ultima, color="#555555", linestyle="--", label=f"Última melhora: geração {ultima}")
    eixo.set(
        title="Teste longo: quando o algoritmo parou de melhorar",
        xlabel="Geração",
        ylabel="Execuções que já não melhoram mais (%)",
        xlim=(0, limite + 20),
        ylim=(0, 104),
    )
    eixo.grid(alpha=0.25)
    eixo.legend(loc="lower right")
    figura.tight_layout()
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


def main():
    for subpasta in ("1_teste_longo", "2_configuracao_final"):
        shutil.rmtree(PASTA_DOS_PRINTS / subpasta, ignore_errors=True)
        (PASTA_DOS_PRINTS / subpasta).mkdir(parents=True)

    tarefas = [
        (PASTA_DO_TESTE_LONGO, "1_teste_longo", "teste longo", e)
        for e in escolher_execucoes(PASTA_DO_TESTE_LONGO, com_mais_tardias=True)
    ] + [
        (PASTA_DE_RESULTADOS, "2_configuracao_final", "configuração final", e)
        for e in escolher_execucoes(PASTA_DE_RESULTADOS, com_mais_tardias=False)
    ]
    nucleos = min(len(tarefas), max(1, (os.cpu_count() or 2) - 2))
    for arquivos, resumo in Parallel(n_jobs=nucleos)(delayed(fotografar)(*t) for t in tarefas):
        print(*resumo)
        print(*arquivos, sep="\n")

    execucoes = pd.read_csv(PASTA_DO_TESTE_LONGO / "execucoes.csv")
    limite = ler_configuracao()["geracoes"]
    desenhar_fim_da_melhora(
        execucoes, limite, PASTA_DOS_PRINTS / "1_teste_longo" / "grafico_fim_da_melhora.png"
    )
    for origem, subpasta in ((PASTA_DO_TESTE_LONGO, "1_teste_longo"), (PASTA_DE_RESULTADOS, "2_configuracao_final")):
        shutil.copy(origem / "evolucao_da_fitness.png", PASTA_DOS_PRINTS / subpasta / "grafico_evolucao.png")


if __name__ == "__main__":
    main()
