"""Roda os experimentos do algoritmo genético e salva os resultados.

    python src/otimizar.py            # experimentos completos
    python src/otimizar.py --rapido --saida /tmp/teste   # conferência rápida

O teste longo, que definiu o limite de gerações, é refeito com:

    python src/otimizar.py --config experimentos/genetico/teste_longo/config.json \\
        --saida experimentos/genetico/teste_longo

Usa só os 455 registros de desenvolvimento.
"""

import argparse
import json
import logging
import os
import platform
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from joblib import Parallel, delayed

from genetico.algoritmo import Configuracao, evoluir
from genetico.dados import dados_de_desenvolvimento
from genetico.entrega import PASTA_DE_RESULTADOS
from genetico.espaco import ESPACOS, NOMES, como_dicionario, criar_modelo_original
from genetico.fitness import avaliar_modelo, criar_particoes

registro = logging.getLogger("genetico")
CONFIGURACAO_PADRAO = PASTA_DE_RESULTADOS / "config.json"


def ler_configuracao(rapido=False, caminho=CONFIGURACAO_PADRAO):
    config = json.loads(Path(caminho).read_text(encoding="utf-8"))
    if rapido:
        config.update(sementes=[1, 2], geracoes=2)
        for experimento in config["experimentos"].values():
            experimento["populacao"] = 6
    return config


def criar_configuracao(config, experimento):
    return Configuracao(
        geracoes=config["geracoes"], paciencia=config["paciencia"], **config["experimentos"][experimento]
    )


def executar(modelo, experimento, semente, configuracao, x, y, particoes):
    """Uma execução completa do algoritmo: linhas por geração e linha final."""
    chave = {"modelo": modelo, "experimento": experimento, "semente": semente}
    geracoes = []
    for estado in evoluir(modelo, x, y, particoes, configuracao, semente):
        geracoes.append({
            **chave,
            "geracao": estado.geracao,
            "melhor_fitness": estado.avaliacao_do_melhor.fitness,
            "fitness_media": estado.fitness_media,
            "diversidade": estado.diversidade,
            "segundos": round(estado.segundos, 3),
        })
    # Primeira geração que alcançou a fitness final.
    geracao_do_melhor = next(
        g["geracao"] for g in geracoes if g["melhor_fitness"] == estado.avaliacao_do_melhor.fitness
    )
    return geracoes, {
        **chave,
        **estado.avaliacao_do_melhor._asdict(),
        "geracoes": estado.geracao,
        "geracao_do_melhor": geracao_do_melhor,
        "avaliacoes": estado.avaliacoes_feitas,
        "segundos": round(sum(g["segundos"] for g in geracoes), 1),
        "genes": json.dumps(como_dicionario(modelo, estado.melhor)),
    }


def rodar(config, nucleos):
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    originais = {m: avaliar_modelo(*criar_modelo_original(m), x, y, particoes) for m in ESPACOS}

    # As execuções são independentes: cada núcleo cuida de uma por vez.
    tarefas = [
        delayed(executar)(modelo, experimento, semente, criar_configuracao(config, experimento), x, y, particoes)
        for modelo in ESPACOS
        for experimento in config["experimentos"]
        for semente in config["sementes"]
    ]
    geracoes, execucoes = [], []
    for linhas, final in Parallel(n_jobs=nucleos, return_as="generator")(tarefas):
        for linha in linhas:
            registro.info(json.dumps({"evento": "geracao", **linha}, ensure_ascii=False))
        geracoes.extend(linhas)
        execucoes.append(final)
    return pd.DataFrame(geracoes), pd.DataFrame(execucoes), originais


def resumir(execucoes):
    colunas = ["fitness", "recall", "f1", "geracoes", "geracao_do_melhor", "avaliacoes", "segundos"]
    resumo = execucoes.groupby(["modelo", "experimento"], sort=False)[colunas].agg(["mean", "std"])
    resumo.columns = [f"{c}_{'media' if e == 'mean' else 'desvio'}" for c, e in resumo.columns]
    return resumo.reset_index()


def escolher_melhores(execucoes, originais):
    """Maior fitness; em empate, a primeira na ordem dos experimentos e sementes."""
    modelos = {}
    for modelo in ESPACOS:
        vencedora = execucoes.loc[execucoes[execucoes["modelo"] == modelo]["fitness"].idxmax()]
        modelos[modelo] = {
            "genes": json.loads(vencedora["genes"]),
            "experimento": vencedora["experimento"],
            "semente": int(vencedora["semente"]),
            "validacao_cruzada": {m: float(vencedora[m]) for m in ("fitness", "recall", "f1")},
            "validacao_cruzada_do_original": originais[modelo]._asdict(),
        }
    return {
        "recomendado": max(modelos, key=lambda m: modelos[m]["validacao_cruzada"]["fitness"]),
        "modelos": modelos,
        "versoes": {"python": platform.python_version(), "scikit-learn": sklearn.__version__},
    }


def desenhar_evolucao(geracoes, originais, caminho):
    figura, eixos = plt.subplots(1, len(ESPACOS), figsize=(12, 4.5))
    cores = {"A": "#1b6ca8", "B": "#d1761a", "C": "#3a8f5c"}
    for eixo, modelo in zip(eixos, ESPACOS):
        dados = geracoes[geracoes["modelo"] == modelo]
        for experimento, grupo in dados.groupby("experimento"):
            # Quem parou antes mantém o último valor até o fim do gráfico.
            curvas = grupo.pivot(index="geracao", columns="semente", values="melhor_fitness")
            curvas = curvas.reindex(range(geracoes["geracao"].max() + 1)).ffill()
            media, desvio = curvas.mean(axis=1), curvas.std(axis=1)
            cor = cores.get(experimento)
            eixo.plot(media.index, media, label=f"Experimento {experimento}", color=cor)
            eixo.fill_between(media.index, media - desvio, media + desvio, alpha=0.15, color=cor)
        eixo.axhline(originais[modelo].fitness, color="#555555", linestyle="--", label="Modelo original")
        eixo.set(title=NOMES[modelo], xlabel="Geração", ylabel="Melhor fitness (validação cruzada)")
        eixo.grid(alpha=0.25)
        eixo.legend()
    figura.suptitle("Evolução da melhor fitness: média e desvio entre sementes")
    figura.tight_layout()
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


def registrar_no_monitoramento(execucoes, config):
    """Grava cada execução em logs/events.jsonl, que o app mostra na aba de monitoramento."""
    raiz = str(Path(__file__).resolve().parents[1])
    if raiz not in sys.path:
        sys.path.append(raiz)
    from src.monitoring.logger import log_ga_experiment

    for execucao in execucoes.to_dict("records"):
        log_ga_experiment(
            experiment_id=f"{execucao['experimento']}-semente-{execucao['semente']}",
            model_name=execucao["modelo"],
            ga_config=asdict(criar_configuracao(config, execucao["experimento"])),
            best_fitness=execucao["fitness"],
            duration_seconds=execucao["segundos"],
            best_params=json.loads(execucao["genes"]),
        )


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rapido", action="store_true", help="versão mínima, só para conferir o fluxo")
    parser.add_argument("--config", type=Path, default=CONFIGURACAO_PADRAO)
    parser.add_argument("--saida", type=Path, default=PASTA_DE_RESULTADOS)
    parser.add_argument("--nucleos", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    opcoes = parser.parse_args(argumentos)
    if opcoes.rapido and opcoes.saida.resolve() == PASTA_DE_RESULTADOS:
        parser.error("--rapido exige --saida, para não sobrescrever os resultados completos")
    if opcoes.config.resolve() != CONFIGURACAO_PADRAO and opcoes.saida.resolve() == PASTA_DE_RESULTADOS:
        parser.error("--config exige --saida, para não misturar resultados de configurações diferentes")

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = ler_configuracao(opcoes.rapido, opcoes.config)
    geracoes, execucoes, originais = rodar(config, opcoes.nucleos)
    melhores = escolher_melhores(execucoes, originais)

    opcoes.saida.mkdir(parents=True, exist_ok=True)
    geracoes.to_csv(opcoes.saida / "historico.csv", index=False)
    execucoes.to_csv(opcoes.saida / "execucoes.csv", index=False)
    resumir(execucoes).to_csv(opcoes.saida / "resumo.csv", index=False)
    (opcoes.saida / "melhores.json").write_text(
        json.dumps(melhores, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    desenhar_evolucao(geracoes, originais, opcoes.saida / "evolucao_da_fitness.png")
    registrar_no_monitoramento(execucoes, config)
    print(f"Resultados salvos em {opcoes.saida}")


if __name__ == "__main__":
    main()
