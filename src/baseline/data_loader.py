"""Carregamento e divisão estratificada do dataset Breast Cancer Wisconsin (Fase 1).

Mantém exatamente o mesmo split da Fase 1 (60% treino, 20% validação, 20% teste,
random_state=42) para garantir comparação justa entre modelos originais e otimizados
via Algoritmo Genético, sem vazamento do conjunto de teste.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
CAMINHO_DATASET_PADRAO = RAIZ_PROJETO / "database" / "data.csv"
RANDOM_STATE_PADRAO = 42


@dataclass(frozen=True)
class DatasetSplits:
    """Conjuntos de dados divididos em treino, validação e teste."""

    x_train: pd.DataFrame
    x_val: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    feature_names: list[str]


def carregar_dataset(caminho: Path = CAMINHO_DATASET_PADRAO) -> tuple[pd.DataFrame, pd.Series]:
    """Lê data.csv, remove colunas auxiliares e codifica diagnosis (B=0, M=1)."""
    df = pd.read_csv(caminho)
    df = df.drop(columns=["id", "Unnamed: 32"], errors="ignore")
    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})
    if df["diagnosis"].isna().any():
        raise ValueError("Foram encontrados valores inesperados na coluna 'diagnosis'.")
    x = df.drop(columns=["diagnosis"])
    y = df["diagnosis"].astype(int)
    return x, y


def carregar_splits(
    caminho: Path = CAMINHO_DATASET_PADRAO,
    random_state: int = RANDOM_STATE_PADRAO,
) -> DatasetSplits:
    """Reproduz a divisão estratificada 60% treino / 20% validação / 20% teste da Fase 1."""
    x, y = carregar_dataset(caminho)

    x_dev, x_test, y_dev, y_test = train_test_split(
        x, y, test_size=0.20, stratify=y, random_state=random_state
    )
    x_train, x_val, y_train, y_val = train_test_split(
        x_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=random_state
    )

    return DatasetSplits(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        feature_names=list(x.columns),
    )
