"""Gera os modelos e as métricas usados pelo app e pela avaliação da LLM.

    python src/gerar_artefatos.py

Treina a configuração escolhida pelo algoritmo genético (melhores.json) e salva
o pipeline com o limiar. Não refaz os experimentos: para isso, use otimizar.py.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parents[1]
for pasta in (RAIZ, RAIZ / "src"):  # permite importar `src.baseline` e `genetico`
    if str(pasta) not in sys.path:
        sys.path.append(str(pasta))

from genetico.dados import dados_de_desenvolvimento, dados_de_teste
from genetico.entrega import PASTA_DE_RESULTADOS, criar_modelo_otimizado, ler_melhores
from genetico.espaco import LIMIAR_PADRAO, NOMES, criar_modelo_original
from genetico.predicao import medir_no_teste
from src.baseline.train_baseline import treinar_e_avaliar_baseline
from src.diagnostico.rotulos import numero

# Nomes usados pelo app e pela LLM para cada modelo do algoritmo genético.
CHAVES = {"regressao_logistica": "logistic_regression", "knn": "knn"}
METRICAS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}


def gerar(pasta_dos_modelos=RAIZ / "models" / "optimized", pasta_dos_resultados=RAIZ / "results"):
    x, y = dados_de_desenvolvimento()
    x_teste, y_teste = dados_de_teste()
    entregues = treinar_e_avaliar_baseline()["modelos"]
    melhores = ler_melhores(PASTA_DE_RESULTADOS)["modelos"]
    pasta_dos_modelos.mkdir(parents=True, exist_ok=True)

    comparacao = {}
    for modelo, chave in CHAVES.items():
        original, _ = criar_modelo_original(modelo)
        otimizado, limiar = criar_modelo_otimizado(modelo)
        metricas_do_original = medir_no_teste(original.fit(x, y), LIMIAR_PADRAO, x_teste, y_teste)
        metricas_do_otimizado = medir_no_teste(otimizado.fit(x, y), limiar, x_teste, y_teste)
        vencedor = melhores[modelo]
        joblib.dump({
            "model_name": chave,
            "pipeline": otimizado,
            "threshold": limiar,
            "best_chromosome": vencedor["genes"],
            "best_experiment_id": vencedor["experimento"],
            "validation_metrics": vencedor["validacao_cruzada"],
            "test_metrics": metricas_do_otimizado,
        }, pasta_dos_modelos / f"{chave}_optimized.joblib")
        comparacao[chave] = {
            "melhor_experimento": vencedor["experimento"],
            "melhor_fitness_validacao": round(vencedor["validacao_cruzada"]["fitness"], 4),
            "melhores_hiperparametros": vencedor["genes"],
            "fase1_teste": entregues[chave]["teste"],  # treinado com 341 registros
            "original_teste": metricas_do_original,  # mesma configuração, com 455
            "otimizado_teste": metricas_do_otimizado,  # também com 455
        }

    (pasta_dos_resultados / "plots").mkdir(parents=True, exist_ok=True)
    (pasta_dos_resultados / "comparison.json").write_text(
        json.dumps(comparacao, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    desenhar(comparacao, pasta_dos_resultados / "plots" / "comparativo_baseline_vs_otimizado.png")
    return comparacao


def desenhar(comparacao, caminho):
    figura, eixos = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    versoes = (("original_teste", "Original", "#8a94a6", -0.2), ("otimizado_teste", "Otimizado", "#1b6ca8", 0.2))
    for eixo, (modelo, chave) in zip(eixos, CHAVES.items()):
        for versao, rotulo, cor, deslocamento in versoes:
            # Duas casas, como nas tabelas: arredondar de novo para menos casas daria valor errado.
            valores = [100 * comparacao[chave][versao][m] for m in METRICAS]
            barras = eixo.bar([i + deslocamento for i in range(len(valores))], valores, 0.38, label=rotulo, color=cor)
            eixo.bar_label(barras, [numero(v, 2) for v in valores], fontsize=7.5, padding=2)
        eixo.set_xticks(range(len(METRICAS)), METRICAS.values())
        eixo.set(title=NOMES[modelo], ylim=(80, 102), ylabel="%")
        eixo.grid(axis="y", alpha=0.25)
        eixo.set_axisbelow(True)
    figura.legend(*eixos[0].get_legend_handles_labels(), loc="lower center", ncols=2)
    figura.suptitle("Conjunto de teste: original x otimizado, treinados com os mesmos 455 registros (eixo a partir de 80%)")
    figura.tight_layout(rect=(0, 0.06, 1, 1))
    figura.savefig(caminho, dpi=150)
    plt.close(figura)


if __name__ == "__main__":
    for chave, versoes in gerar().items():
        for versao in ("fase1_teste", "original_teste", "otimizado_teste"):
            m = versoes[versao]
            print(f"{chave:20} {versao:16} recall={m['recall']:.4f} f1={m['f1']:.4f} {m['matriz_confusao']}")
