import json

import pytest

import genetico.dados as dados
from genetico.espaco import criar_modelo_original
from train import avaliar


def test_desenvolvimento_e_teste_nao_se_misturam():
    x_des, y_des = dados.dados_de_desenvolvimento()
    x_teste, y_teste = dados.dados_de_teste()
    assert (len(x_des), len(x_teste)) == (455, 114)
    assert set(x_des.index).isdisjoint(x_teste.index)
    assert x_des.index.equals(y_des.index) and x_teste.index.equals(y_teste.index)


@pytest.mark.parametrize(
    "modelo, esperado",
    [
        ("regressao_logistica", {"vn": 71, "fp": 1, "fn": 2, "vp": 40}),
        ("knn", {"vn": 71, "fp": 1, "fn": 5, "vp": 37}),
    ],
)
def test_reproduz_os_numeros_entregues_na_fase_1(modelo, esperado):
    pipeline, _ = criar_modelo_original(modelo)
    pipeline.fit(*dados.dados_de_treino_da_fase1())
    assert avaliar(pipeline, *dados.dados_de_teste())["matriz_confusao"] == esperado


def test_otimizacao_nao_recebe_registros_de_teste(monkeypatch, tmp_path):
    """Roda o comando de otimização e confere os dados que chegam ao algoritmo."""
    import otimizar

    indices_de_teste = set(dados.dados_de_teste()[0].index)
    recebidos = []
    evoluir_real = otimizar.evoluir

    def evoluir_vigiado(modelo, x, y, *args, **kwargs):
        recebidos.append((set(x.index), set(y.index)))
        return evoluir_real(modelo, x, y, *args, **kwargs)

    def proibido():
        raise AssertionError("a otimização pediu o conjunto de teste")

    monkeypatch.setattr(otimizar, "evoluir", evoluir_vigiado)
    monkeypatch.setattr(dados, "dados_de_teste", proibido)
    otimizar.main(["--rapido", "--saida", str(tmp_path), "--nucleos", "1"])

    assert recebidos
    for x_indices, y_indices in recebidos:
        assert x_indices == y_indices and len(x_indices) == 455
        assert x_indices.isdisjoint(indices_de_teste)
    assert json.loads((tmp_path / "melhores.json").read_text(encoding="utf-8"))["modelos"]
