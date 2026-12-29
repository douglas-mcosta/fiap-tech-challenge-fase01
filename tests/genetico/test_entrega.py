import json

import pytest

from comparar import intervalo, medir, sortear_reamostragens
from genetico.dados import dados_de_desenvolvimento
from genetico.entrega import criar_modelo_otimizado
from genetico.espaco import ESPACOS, como_dicionario

GENES = {
    "regressao_logistica": (0.5, "l1", "balanced", 0.35),
    "knn": (7, "distance", 1, 0.4),
}


@pytest.fixture
def pasta(tmp_path):
    melhores = {
        "recomendado": "knn",
        "modelos": {m: {"genes": como_dicionario(m, GENES[m])} for m in ESPACOS},
    }
    (tmp_path / "melhores.json").write_text(json.dumps(melhores), encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize("modelo", list(ESPACOS))
def test_entrega_modelo_treinavel_com_os_genes_salvos(modelo, pasta):
    x, y = dados_de_desenvolvimento()
    pipeline, limiar = criar_modelo_otimizado(modelo, pasta)
    parametros = pipeline.named_steps["modelo"].get_params()
    esperado = como_dicionario(modelo, GENES[modelo])
    assert limiar == esperado.pop("limiar")
    assert {nome: parametros[nome] for nome in esperado} == esperado
    probabilidade = pipeline.fit(x, y).predict_proba(x)[:, 1]
    assert ((probabilidade >= limiar) == y).mean() > 0.9


def test_sem_nome_usa_o_recomendado(pasta):
    pipeline, limiar = criar_modelo_otimizado(pasta=pasta)
    assert pipeline.named_steps["modelo"].n_neighbors == 7 and limiar == 0.4


def test_nome_desconhecido_avisa(pasta):
    with pytest.raises(ValueError, match="Modelo desconhecido"):
        criar_modelo_otimizado("svm", pasta)


def test_medidas_da_comparacao():
    import numpy as np

    y = np.array([0] * 6 + [1] * 4)
    previsto = np.array([0] * 5 + [1] + [1] * 3 + [0])
    reamostragens = sortear_reamostragens(y, quantidade=200)
    assert all(y[i].sum() == 4 for i in reamostragens)
    medida = medir(y, previsto, reamostragens)
    assert (medida["vn"], medida["fp"], medida["fn"], medida["vp"]) == (5, 1, 1, 3)
    assert medida["recall"] == 0.75 and medida["accuracy"] == 0.8
    assert medida["recall_ic95"][0] <= 0.75 <= medida["recall_ic95"][1]
    assert intervalo(range(101)) == [2.5, 97.5]
