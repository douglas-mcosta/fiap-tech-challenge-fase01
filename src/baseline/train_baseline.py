"""Reprodução dos modelos baseline da Fase 1 (Regressão Logística e KNN).

Calcula métricas de validação e teste (Accuracy, Precision, Recall, F1, ROC-AUC
e matriz de confusão) e persiste os artefatos em models/baseline/ e results/.
"""

import json
from pathlib import Path
from typing import Any

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline.data_loader import RAIZ_PROJETO, DatasetSplits, carregar_splits

PASTA_MODELOS_BASELINE = RAIZ_PROJETO / "models" / "baseline"
PASTA_RESULTADOS = RAIZ_PROJETO / "results"


def calcular_metricas(modelo: Pipeline, x, y) -> dict[str, Any]:
    """Calcula métricas clínicas e estatísticas de classificação binária (Maligno=1)."""
    y_pred = modelo.predict(x)
    y_prob = modelo.predict_proba(x)[:, 1]
    vn, fp, fn, vp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "precision": round(float(precision_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, y_prob)), 4),
        "matriz_confusao": {
            "vn": int(vn),
            "fp": int(fp),
            "fn": int(fn),
            "vp": int(vp),
        },
    }


def criar_modelos_baseline() -> dict[str, Pipeline]:
    """Instancia exatamente os dois pipelines da Fase 1."""
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "knn": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", KNeighborsClassifier(n_neighbors=5)),
            ]
        ),
    }


def treinar_e_avaliar_baseline(splits: DatasetSplits | None = None) -> dict[str, Any]:
    """Treina, avalia e persiste os modelos baseline da Fase 1."""
    if splits is None:
        splits = carregar_splits()

    modelos = criar_modelos_baseline()
    PASTA_MODELOS_BASELINE.mkdir(parents=True, exist_ok=True)
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)

    resultados: dict[str, Any] = {
        "dataset": {
            "n_train": len(splits.x_train),
            "n_val": len(splits.x_val),
            "n_test": len(splits.x_test),
            "n_features": len(splits.feature_names),
        },
        "modelos": {},
    }

    for nome, pipeline in modelos.items():
        pipeline.fit(splits.x_train, splits.y_train)
        metricas_val = calcular_metricas(pipeline, splits.x_val, splits.y_val)
        metricas_test = calcular_metricas(pipeline, splits.x_test, splits.y_test)

        joblib.dump(pipeline, PASTA_MODELOS_BASELINE / f"{nome}.joblib")

        resultados["modelos"][nome] = {
            "hiperparametros": (
                {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "class_weight": None}
                if nome == "logistic_regression"
                else {"n_neighbors": 5, "weights": "uniform", "metric": "minkowski", "p": 2}
            ),
            "validacao": metricas_val,
            "teste": metricas_test,
        }

    (PASTA_RESULTADOS / "baseline_metrics.json").write_text(
        json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return resultados


if __name__ == "__main__":
    res = treinar_e_avaliar_baseline()
    for nome, dados in res["modelos"].items():
        t = dados["teste"]
        print(
            f"[BASELINE {nome}] Teste -> "
            f"Acc={t['accuracy']:.4f} | Prec={t['precision']:.4f} | "
            f"Recall={t['recall']:.4f} | F1={t['f1']:.4f} | "
            f"AUC={t['roc_auc']:.4f} | FN={t['matriz_confusao']['fn']}"
        )
