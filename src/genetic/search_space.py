"""Espaço de busca e codificação genética (cromossomos) para Regressão Logística e KNN."""

import math
import random
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class GeneSpec:
    """Especificação de um gene (hiperparâmetro) no cromossomo."""

    name: str
    kind: str  # "float", "log_float", "int", "categorical"
    low: float | None = None
    high: float | None = None
    choices: tuple[Any, ...] | None = None

    def sample(self, rng: random.Random) -> Any:
        if self.kind == "float":
            assert self.low is not None and self.high is not None
            return round(rng.uniform(self.low, self.high), 4)
        if self.kind == "log_float":
            assert self.low is not None and self.high is not None
            val = 10 ** rng.uniform(math.log10(self.low), math.log10(self.high))
            return float(f"{val:.6g}")
        if self.kind == "int":
            assert self.low is not None and self.high is not None
            return rng.randint(int(self.low), int(self.high))
        if self.kind == "categorical":
            assert self.choices is not None
            return rng.choice(self.choices)
        raise ValueError(f"Tipo de gene desconhecido: {self.kind}")

    def mutate(self, current_value: Any, rng: random.Random) -> Any:
        if self.kind == "float":
            assert self.low is not None and self.high is not None
            span = self.high - self.low
            mutated = float(current_value) + rng.gauss(0, span * 0.15)
            return round(min(max(mutated, self.low), self.high), 4)
        if self.kind == "log_float":
            assert self.low is not None and self.high is not None
            log_low, log_high = math.log10(self.low), math.log10(self.high)
            log_cur = math.log10(max(float(current_value), self.low))
            mutated_log = log_cur + rng.gauss(0, (log_high - log_low) * 0.15)
            mutated_log = min(max(mutated_log, log_low), log_high)
            return float(f"{10 ** mutated_log:.6g}")
        if self.kind == "int":
            assert self.low is not None and self.high is not None
            step = rng.choice([-3, -2, -1, 1, 2, 3])
            return int(min(max(int(current_value) + step, int(self.low)), int(self.high)))
        if self.kind == "categorical":
            assert self.choices is not None
            others = [c for c in self.choices if c != current_value]
            return rng.choice(others) if others else current_value
        raise ValueError(f"Tipo de gene desconhecido: {self.kind}")


SEARCH_SPACES: dict[str, list[GeneSpec]] = {
    "logistic_regression": [
        GeneSpec("C", "log_float", low=1e-3, high=100.0),
        GeneSpec("penalty", "categorical", choices=("l1", "l2")),
        GeneSpec("solver", "categorical", choices=("liblinear", "saga")),
        GeneSpec("class_weight", "categorical", choices=(None, "balanced")),
        GeneSpec("tol", "log_float", low=1e-5, high=1e-2),
        GeneSpec("threshold", "float", low=0.30, high=0.70),
    ],
    "knn": [
        GeneSpec("n_neighbors", "int", low=1, high=31),
        GeneSpec("weights", "categorical", choices=("uniform", "distance")),
        GeneSpec("metric", "categorical", choices=("euclidean", "manhattan", "minkowski")),
        GeneSpec("p", "int", low=1, high=5),
        GeneSpec("leaf_size", "int", low=10, high=60),
        GeneSpec("threshold", "float", low=0.30, high=0.70),
    ],
}


def get_search_space(model_name: str) -> list[GeneSpec]:
    """Retorna a lista de genes (hiperparâmetros) para o modelo informado."""
    if model_name not in SEARCH_SPACES:
        raise ValueError(f"Modelo não suportado: {model_name}. Use um de {list(SEARCH_SPACES)}.")
    return SEARCH_SPACES[model_name]


def build_pipeline(model_name: str, chromosome: dict[str, Any]) -> tuple[Pipeline, float]:
    """Constrói o pipeline scikit-learn e retorna (pipeline, decision_threshold)."""
    threshold = float(chromosome.get("threshold", 0.5))

    if model_name == "logistic_regression":
        estimator = LogisticRegression(
            C=float(chromosome["C"]),
            penalty=chromosome["penalty"],
            solver=chromosome["solver"],
            class_weight=chromosome["class_weight"],
            tol=float(chromosome["tol"]),
            max_iter=2000,
            random_state=42,
        )
    elif model_name == "knn":
        metric = chromosome["metric"]
        kwargs: dict[str, Any] = {
            "n_neighbors": int(chromosome["n_neighbors"]),
            "weights": chromosome["weights"],
            "metric": metric,
            "leaf_size": int(chromosome["leaf_size"]),
        }
        if metric == "minkowski":
            kwargs["p"] = int(chromosome["p"])
        estimator = KNeighborsClassifier(**kwargs)
    else:
        raise ValueError(f"Modelo não suportado: {model_name}")

    pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
    return pipeline, threshold


def predict_with_threshold(pipeline: Pipeline, x, threshold: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Retorna (predicoes_binarias, probabilidades_maligno) aplicando o limiar de decisão."""
    probs = pipeline.predict_proba(x)[:, 1]
    preds = (probs >= threshold).astype(int)
    return preds, probs
