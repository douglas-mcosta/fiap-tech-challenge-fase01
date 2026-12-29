import json

import joblib

from genetico.dados import dados_de_teste
from genetico.entrega import ler_melhores
from genetico.predicao import medir_no_teste
from gerar_artefatos import CHAVES, gerar
from src.genetico.predicao import predict_with_threshold


def test_artefatos_seguem_o_formato_lido_pelo_app(tmp_path):
    comparacao = gerar(tmp_path / "models", tmp_path / "results")
    assert json.loads((tmp_path / "results" / "comparison.json").read_text(encoding="utf-8")) == comparacao
    x, y = dados_de_teste()
    melhores = ler_melhores()["modelos"]
    for modelo, chave in CHAVES.items():
        artefato = joblib.load(tmp_path / "models" / f"{chave}_optimized.joblib")
        assert artefato["best_chromosome"] == melhores[modelo]["genes"]
        assert artefato["threshold"] == melhores[modelo]["genes"]["limiar"]
        assert artefato["test_metrics"] == medir_no_teste(artefato["pipeline"], artefato["threshold"], x, y)
        previsto, probabilidades = predict_with_threshold(artefato["pipeline"], x, artefato["threshold"])
        assert ((probabilidades >= artefato["threshold"]) == previsto).all()


def test_artefatos_batem_com_a_comparacao_oficial(tmp_path):
    from genetico.entrega import PASTA_DE_RESULTADOS

    oficial = json.loads((PASTA_DE_RESULTADOS / "comparacao.json").read_text(encoding="utf-8"))
    comparacao = gerar(tmp_path / "models", tmp_path / "results")
    versoes = {"fase1_teste": "referencia_fase1", "original_teste": "original", "otimizado_teste": "otimizado"}
    for modelo, chave in CHAVES.items():
        for aqui, la in versoes.items():
            matriz = comparacao[chave][aqui]["matriz_confusao"]
            assert matriz == {k: oficial[modelo][la][k] for k in ("vn", "fp", "fn", "vp")}
