"""Motor de Algoritmo Genético para otimização de hiperparâmetros de modelos médicos."""

import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from src.baseline.data_loader import DatasetSplits
from src.genetic.search_space import GeneSpec, build_pipeline, get_search_space, predict_with_threshold


@dataclass(frozen=True)
class GAConfig:
    """Configuração de execução do Algoritmo Genético."""

    experiment_id: str
    population_size: int = 30
    generations: int = 20
    mutation_rate: float = 0.15
    crossover_rate: float = 0.85
    elitism_count: int = 2
    selection_method: str = "tournament"  # "tournament" ou "roulette"
    tournament_size: int = 3
    random_state: int = 42


@dataclass
class GenerationStats:
    """Estatísticas de uma geração da evolução genética."""

    generation: int
    best_fitness: float
    mean_fitness: float
    std_fitness: float
    best_chromosome: dict[str, Any]


@dataclass
class GAResult:
    """Resultado completo de uma execução do Algoritmo Genético."""

    model_name: str
    config: GAConfig
    best_chromosome: dict[str, Any]
    best_fitness: float
    validation_metrics: dict[str, Any]
    history: list[GenerationStats]
    duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "config": asdict(self.config),
            "best_chromosome": self.best_chromosome,
            "best_fitness": round(self.best_fitness, 4),
            "validation_metrics": self.validation_metrics,
            "duration_seconds": round(self.duration_seconds, 3),
            "history": [
                {
                    "generation": g.generation,
                    "best_fitness": round(g.best_fitness, 4),
                    "mean_fitness": round(g.mean_fitness, 4),
                    "std_fitness": round(g.std_fitness, 4),
                }
                for g in self.history
            ],
        }


def compute_clinical_metrics(pipeline, x, y, threshold: float = 0.5) -> dict[str, Any]:
    """Calcula métricas clínicas completas aplicando o threshold otimizado."""
    y_pred, y_prob = predict_with_threshold(pipeline, x, threshold)
    vn, fp, fn, vp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "matriz_confusao": {"vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)},
    }


def clinical_fitness_score(metrics: dict[str, Any]) -> float:
    """Função fitness orientada ao contexto médico.

    Prioriza Recall (redução de falsos negativos em tumores malignos),
    equilibrado com F1-score (evita excesso de falsos positivos) e Accuracy.
    """
    return float(
        0.50 * metrics["recall"]
        + 0.35 * metrics["f1"]
        + 0.15 * metrics["accuracy"]
    )


class GeneticOptimizer:
    """Algoritmo Genético completo com seleção, crossover, mutação e elitismo."""

    def __init__(self, model_name: str, splits: DatasetSplits, config: GAConfig) -> None:
        self.model_name = model_name
        self.splits = splits
        self.config = config
        self.genes: list[GeneSpec] = get_search_space(model_name)
        self.rng = random.Random(config.random_state)
        self._fitness_cache: dict[tuple[tuple[str, Any], ...], tuple[float, dict[str, Any]]] = {}

    def sample_chromosome(self) -> dict[str, Any]:
        """Gera um indivíduo aleatório dentro do espaço de hiperparâmetros."""
        return {gene.name: gene.sample(self.rng) for gene in self.genes}

    def initialize_population(self) -> list[dict[str, Any]]:
        """Cria a população inicial."""
        return [self.sample_chromosome() for _ in range(self.config.population_size)]

    def evaluate(self, chromosome: dict[str, Any]) -> tuple[float, dict[str, Any]]:
        """Treina no conjunto de treino e avalia fitness exclusivamente na validação."""
        cache_key = tuple(sorted(chromosome.items()))
        if cache_key in self._fitness_cache:
            return self._fitness_cache[cache_key]

        pipeline, threshold = build_pipeline(self.model_name, chromosome)
        pipeline.fit(self.splits.x_train, self.splits.y_train)
        metrics = compute_clinical_metrics(pipeline, self.splits.x_val, self.splits.y_val, threshold)
        score = clinical_fitness_score(metrics)
        self._fitness_cache[cache_key] = (score, metrics)
        return score, metrics

    def select_parent(self, evaluated_pop: list[tuple[dict[str, Any], float]]) -> dict[str, Any]:
        """Seleciona um pai via Torneio ou Roleta."""
        if self.config.selection_method == "tournament":
            k = min(self.config.tournament_size, len(evaluated_pop))
            competitors = self.rng.sample(evaluated_pop, k)
            winner = max(competitors, key=lambda item: item[1])
            return dict(winner[0])

        if self.config.selection_method == "roulette":
            total_fitness = sum(max(score, 1e-6) for _, score in evaluated_pop)
            pick = self.rng.uniform(0, total_fitness)
            cumulative = 0.0
            for chrom, score in evaluated_pop:
                cumulative += max(score, 1e-6)
                if cumulative >= pick:
                    return dict(chrom)
            return dict(evaluated_pop[-1][0])

        raise ValueError(f"Método de seleção desconhecido: {self.config.selection_method}")

    def crossover(
        self, parent1: dict[str, Any], parent2: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Crossover uniforme por gene."""
        if self.rng.random() > self.config.crossover_rate:
            return dict(parent1), dict(parent2)

        child1: dict[str, Any] = {}
        child2: dict[str, Any] = {}
        for gene in self.genes:
            if self.rng.random() < 0.5:
                child1[gene.name] = parent1[gene.name]
                child2[gene.name] = parent2[gene.name]
            else:
                child1[gene.name] = parent2[gene.name]
                child2[gene.name] = parent1[gene.name]
        return child1, child2

    def mutate(self, chromosome: dict[str, Any]) -> dict[str, Any]:
        """Aplica mutação por gene conforme a taxa de mutação configurada."""
        mutated = dict(chromosome)
        for gene in self.genes:
            if self.rng.random() < self.config.mutation_rate:
                mutated[gene.name] = gene.mutate(mutated[gene.name], self.rng)
        return mutated

    def run(self) -> GAResult:
        """Executa o ciclo evolutivo completo e retorna o melhor indivíduo e histórico."""
        start_time = time.perf_counter()
        population = self.initialize_population()
        history: list[GenerationStats] = []

        best_overall_chrom: dict[str, Any] = {}
        best_overall_fitness = -1.0
        best_overall_metrics: dict[str, Any] = {}

        for gen in range(1, self.config.generations + 1):
            evaluated: list[tuple[dict[str, Any], float, dict[str, Any]]] = []
            for chrom in population:
                score, metrics = self.evaluate(chrom)
                evaluated.append((chrom, score, metrics))

            evaluated.sort(key=lambda item: item[1], reverse=True)
            scores = [item[1] for item in evaluated]

            gen_best_chrom, gen_best_score, gen_best_metrics = evaluated[0]
            if gen_best_score > best_overall_fitness:
                best_overall_fitness = gen_best_score
                best_overall_chrom = dict(gen_best_chrom)
                best_overall_metrics = gen_best_metrics

            history.append(
                GenerationStats(
                    generation=gen,
                    best_fitness=gen_best_score,
                    mean_fitness=float(np.mean(scores)),
                    std_fitness=float(np.std(scores)),
                    best_chromosome=dict(gen_best_chrom),
                )
            )

            # Elitismo
            elites = [dict(item[0]) for item in evaluated[: self.config.elitism_count]]
            next_population: list[dict[str, Any]] = list(elites)
            eval_pairs = [(item[0], item[1]) for item in evaluated]

            while len(next_population) < self.config.population_size:
                p1 = self.select_parent(eval_pairs)
                p2 = self.select_parent(eval_pairs)
                c1, c2 = self.crossover(p1, p2)
                next_population.append(self.mutate(c1))
                if len(next_population) < self.config.population_size:
                    next_population.append(self.mutate(c2))

            population = next_population

        duration = time.perf_counter() - start_time
        return GAResult(
            model_name=self.model_name,
            config=self.config,
            best_chromosome=best_overall_chrom,
            best_fitness=best_overall_fitness,
            validation_metrics=best_overall_metrics,
            history=history,
            duration_seconds=duration,
        )
