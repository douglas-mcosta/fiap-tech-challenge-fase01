"""Testes unitários do Algoritmo Genético (espaço de busca, operadores e evolução)."""

import random

from src.baseline.data_loader import carregar_splits
from src.genetic.engine import GAConfig, GeneticOptimizer, clinical_fitness_score
from src.genetic.search_space import build_pipeline, get_search_space, predict_with_threshold


def test_espaco_de_busca_e_mutacao_respeitam_limites():
    rng = random.Random(123)
    for model_name in ("logistic_regression", "knn"):
        genes = get_search_space(model_name)
        chrom = {g.name: g.sample(rng) for g in genes}
        for g in genes:
            val = g.mutate(chrom[g.name], rng)
            if g.kind in ("float", "log_float", "int"):
                assert g.low <= val <= g.high
            elif g.kind == "categorical":
                assert val in g.choices


def test_clinical_fitness_prioriza_recall():
    alto_recall = clinical_fitness_score({"recall": 0.98, "f1": 0.94, "accuracy": 0.95})
    baixo_recall = clinical_fitness_score({"recall": 0.80, "f1": 0.94, "accuracy": 0.95})
    assert alto_recall > baixo_recall


def test_operadores_crossover_e_selecao():
    splits = carregar_splits()
    for method in ("tournament", "roulette"):
        cfg = GAConfig(
            experiment_id=f"test_{method}",
            population_size=6,
            generations=2,
            mutation_rate=0.2,
            selection_method=method,
            random_state=42,
        )
        opt = GeneticOptimizer("logistic_regression", splits, cfg)
        pop = opt.initialize_population()
        assert len(pop) == 6

        c1, c2 = opt.crossover(pop[0], pop[1])
        assert set(c1.keys()) == set(pop[0].keys())
        assert set(c2.keys()) == set(pop[1].keys())

        evaluated = [(p, 0.8 + i * 0.02) for i, p in enumerate(pop)]
        parent = opt.select_parent(evaluated)
        assert set(parent.keys()) == set(pop[0].keys())


def test_execucao_rapida_genetic_optimizer_ambos_modelos():
    splits = carregar_splits()
    for model_name in ("logistic_regression", "knn"):
        cfg = GAConfig(
            experiment_id="smoke_test",
            population_size=6,
            generations=3,
            mutation_rate=0.2,
            elitism_count=1,
            random_state=42,
        )
        opt = GeneticOptimizer(model_name, splits, cfg)
        result = opt.run()

        assert result.best_fitness > 0.85
        assert len(result.history) == 3
        pipeline, threshold = build_pipeline(model_name, result.best_chromosome)
        pipeline.fit(splits.x_train, splits.y_train)
        preds, probs = predict_with_threshold(pipeline, splits.x_test, threshold)
        assert len(preds) == len(splits.y_test)
        assert all(0.0 <= p <= 1.0 for p in probs)
