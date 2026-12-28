"""Testes unitários do carregamento de dados e modelos baseline da Fase 1."""

from src.baseline.data_loader import carregar_dataset, carregar_splits
from src.baseline.train_baseline import criar_modelos_baseline, treinar_e_avaliar_baseline


def test_carregar_dataset_formato_e_alvo():
    x, y = carregar_dataset()
    assert len(x) == 569
    assert x.shape[1] == 30
    assert set(y.unique()) == {0, 1}
    assert "id" not in x.columns
    assert "Unnamed: 32" not in x.columns


def test_carregar_splits_estratificados_sem_vazamento():
    splits = carregar_splits()
    total = len(splits.x_train) + len(splits.x_val) + len(splits.x_test)
    assert total == 569

    # Sem sobreposição de índices entre treino, validação e teste
    idx_train = set(splits.x_train.index)
    idx_val = set(splits.x_val.index)
    idx_test = set(splits.x_test.index)
    assert idx_train.isdisjoint(idx_val)
    assert idx_train.isdisjoint(idx_test)
    assert idx_val.isdisjoint(idx_test)


def test_modelos_baseline_treinam_e_atingem_desempenho_minimo():
    modelos = criar_modelos_baseline()
    assert set(modelos.keys()) == {"logistic_regression", "knn"}

    res = treinar_e_avaliar_baseline()
    for nome in ("logistic_regression", "knn"):
        metricas_teste = res["modelos"][nome]["teste"]
        assert metricas_teste["accuracy"] >= 0.90
        assert metricas_teste["recall"] >= 0.85
        assert metricas_teste["f1"] >= 0.88
