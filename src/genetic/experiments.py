"""Execução dos 3 experimentos de Algoritmo Genético e comparativo com o Baseline (Fase 1)."""

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from src.baseline.data_loader import RAIZ_PROJETO, DatasetSplits, carregar_splits
from src.baseline.train_baseline import treinar_e_avaliar_baseline
from src.genetic.engine import GAConfig, GeneticOptimizer, compute_clinical_metrics
from src.genetic.search_space import build_pipeline
from src.monitoring.logger import log_ga_experiment

matplotlib.use("Agg")

PASTA_MODELOS_OTIMIZADOS = RAIZ_PROJETO / "models" / "optimized"
PASTA_RESULTADOS = RAIZ_PROJETO / "results"
PASTA_PLOTS = PASTA_RESULTADOS / "plots"

EXPERIMENT_CONFIGS: list[GAConfig] = [
    GAConfig(
        experiment_id="exp1_conservador",
        population_size=20,
        generations=20,
        mutation_rate=0.05,
        crossover_rate=0.80,
        elitism_count=1,
        selection_method="roulette",
        tournament_size=2,
        random_state=42,
    ),
    GAConfig(
        experiment_id="exp2_balanceado",
        population_size=35,
        generations=25,
        mutation_rate=0.15,
        crossover_rate=0.85,
        elitism_count=2,
        selection_method="tournament",
        tournament_size=3,
        random_state=42,
    ),
    GAConfig(
        experiment_id="exp3_exploratorio",
        population_size=50,
        generations=30,
        mutation_rate=0.25,
        crossover_rate=0.90,
        elitism_count=3,
        selection_method="tournament",
        tournament_size=4,
        random_state=42,
    ),
]


def gerar_grafico_convergencia(model_name: str, exp_results: list[dict[str, Any]]) -> Path:
    """Gera gráfico da evolução do fitness (melhor indivíduo por geração) nos 3 experimentos."""
    PASTA_PLOTS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 4.5))

    for exp in exp_results:
        gens = [h["generation"] for h in exp["history"]]
        best_vals = [h["best_fitness"] for h in exp["history"]]
        exp_id = exp["config"]["experiment_id"]
        ax.plot(gens, best_vals, marker="o", markersize=3, linewidth=2, label=exp_id)

    titulo_modelo = "Regressão Logística" if model_name == "logistic_regression" else "KNN"
    ax.set_title(f"Convergência do Algoritmo Genético — {titulo_modelo}")
    ax.set_xlabel("Geração")
    ax.set_ylabel("Fitness Clínico (Validação)")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend()
    fig.tight_layout()

    caminho = PASTA_PLOTS / f"convergencia_{model_name}.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def gerar_grafico_comparativo(comparison: dict[str, Any]) -> Path:
    """Gera gráfico comparando Baseline (Fase 1) vs. Otimizado (Fase 2) no conjunto de teste."""
    PASTA_PLOTS.mkdir(parents=True, exist_ok=True)
    metricas_chave = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    labels = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    x = np.arange(len(metricas_chave))
    largura = 0.35

    for idx, (model_key, titulo) in enumerate(
        [("logistic_regression", "Regressão Logística"), ("knn", "KNN")]
    ):
        ax = axes[idx]
        base_vals = [comparison[model_key]["baseline_teste"][m] for m in metricas_chave]
        opt_vals = [comparison[model_key]["otimizado_teste"][m] for m in metricas_chave]

        b1 = ax.bar(x - largura / 2, base_vals, largura, label="Original (Fase 1)", color="#64748b")
        b2 = ax.bar(x + largura / 2, opt_vals, largura, label="Otimizado (AG Fase 2)", color="#2563eb")

        ax.set_title(titulo)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylim(0.80, 1.03)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.legend(loc="lower right")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.suptitle("Comparativo no Conjunto de Teste: Fase 1 (Original) vs. Fase 2 (Otimizado com AG)")
    fig.tight_layout()
    caminho = PASTA_PLOTS / "comparativo_baseline_vs_otimizado.png"
    fig.savefig(caminho, dpi=150)
    plt.close(fig)
    return caminho


def executar_experimentos(
    splits: DatasetSplits | None = None,
    configs: list[GAConfig] | None = None,
) -> dict[str, Any]:
    """Executa os 3 experimentos de AG para cada modelo da Fase 1 e salva todos os artefatos."""
    if splits is None:
        splits = carregar_splits()
    if configs is None:
        configs = EXPERIMENT_CONFIGS

    baseline_res = treinar_e_avaliar_baseline(splits)
    PASTA_MODELOS_OTIMIZADOS.mkdir(parents=True, exist_ok=True)
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    all_experiments: dict[str, list[dict[str, Any]]] = {}
    comparison: dict[str, Any] = {}

    for model_name in ("logistic_regression", "knn"):
        model_exp_list: list[dict[str, Any]] = []
        best_ga_result = None

        for cfg in configs:
            optimizer = GeneticOptimizer(model_name=model_name, splits=splits, config=cfg)
            result = optimizer.run()
            result_dict = result.to_dict()
            model_exp_list.append(result_dict)

            log_ga_experiment(
                experiment_id=cfg.experiment_id,
                model_name=model_name,
                ga_config=asdict(cfg),
                best_fitness=result.best_fitness,
                duration_seconds=result.duration_seconds,
                best_params=result.best_chromosome,
            )

            if best_ga_result is None or result.best_fitness > best_ga_result.best_fitness:
                best_ga_result = result

        assert best_ga_result is not None
        all_experiments[model_name] = model_exp_list
        gerar_grafico_convergencia(model_name, model_exp_list)

        # Treinar melhor modelo encontrado (com hiperparâmetros escolhidos pela validação)
        best_pipeline, best_threshold = build_pipeline(model_name, best_ga_result.best_chromosome)
        best_pipeline.fit(splits.x_train, splits.y_train)
        test_metrics = compute_clinical_metrics(
            best_pipeline, splits.x_test, splits.y_test, threshold=best_threshold
        )

        # Salvar artefato do modelo otimizado (pipeline + threshold + metadados)
        artifact = {
            "model_name": model_name,
            "pipeline": best_pipeline,
            "threshold": best_threshold,
            "best_chromosome": best_ga_result.best_chromosome,
            "best_experiment_id": best_ga_result.config.experiment_id,
            "validation_metrics": best_ga_result.validation_metrics,
            "test_metrics": test_metrics,
        }
        joblib.dump(artifact, PASTA_MODELOS_OTIMIZADOS / f"{model_name}_optimized.joblib")

        baseline_test = baseline_res["modelos"][model_name]["teste"]
        comparison[model_name] = {
            "melhor_experimento": best_ga_result.config.experiment_id,
            "melhor_fitness_validacao": round(best_ga_result.best_fitness, 4),
            "melhores_hiperparametros": best_ga_result.best_chromosome,
            "baseline_teste": baseline_test,
            "otimizado_teste": test_metrics,
            "delta_teste": {
                metric: round(test_metrics[metric] - baseline_test[metric], 4)
                for metric in ("accuracy", "precision", "recall", "f1", "roc_auc")
            },
            "delta_falsos_negativos": (
                test_metrics["matriz_confusao"]["fn"] - baseline_test["matriz_confusao"]["fn"]
            ),
        }

    gerar_grafico_comparativo(comparison)

    (PASTA_RESULTADOS / "ga_experiments.json").write_text(
        json.dumps(all_experiments, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (PASTA_RESULTADOS / "comparison.json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return {"experiments": all_experiments, "comparison": comparison}


if __name__ == "__main__":
    out = executar_experimentos()
    print("\n=== RESUMO COMPARATIVO (CONJUNTO DE TESTE) ===")
    for model_name, comp in out["comparison"].items():
        b = comp["baseline_teste"]
        o = comp["otimizado_teste"]
        print(
            f"\n[{model_name}] Melhor Exp: {comp['melhor_experimento']} "
            f"(Fitness Val={comp['melhor_fitness_validacao']:.4f})"
        )
        print(
            f"  Baseline : Acc={b['accuracy']:.4f} | Recall={b['recall']:.4f} | "
            f"F1={b['f1']:.4f} | FN={b['matriz_confusao']['fn']}"
        )
        print(
            f"  Otimizado: Acc={o['accuracy']:.4f} | Recall={o['recall']:.4f} | "
            f"F1={o['f1']:.4f} | FN={o['matriz_confusao']['fn']}"
        )
        print(f"  Params   : {comp['melhores_hiperparametros']}")
