import pytest

from src.baseline.data_loader import carregar_splits
from src.diagnostico.caso import (
    NOMES, SITUACOES, Caso, Resultado, agrupar_por_situacao, avaliar, carregar_modelos, resumir,
)
from src.diagnostico.rotulos import numero, porcentagem, rotulo


@pytest.fixture(scope="module")
def teste():
    s = carregar_splits()
    return s.x_test, [bool(v) for v in s.y_test]


@pytest.mark.parametrize("nome", list(NOMES))
def test_previsoes_iguais_as_dos_modelos_salvos(nome, teste):
    x, reais = teste
    modelo = carregar_modelos()[nome]
    casos = avaliar(x, modelo, reais)
    assert len(casos) == 114
    for versao in ("original", "otimizado"):
        pipeline, limiar = modelo[versao]
        probabilidades = pipeline.predict_proba(x)[:, 1]
        for caso, probabilidade, real in zip(casos, probabilidades, reais):
            resultado = getattr(caso, versao)
            assert resultado.probabilidade == probabilidade
            assert resultado.maligno == (probabilidade >= limiar)
            assert resultado.acertou == (resultado.maligno == real)
    grupos = agrupar_por_situacao(casos)
    assert all(grupos.values())
    assert sorted(p for posicoes in grupos.values() for p in posicoes) == list(range(114))


def test_real_nao_informado_nao_tem_acerto(teste):
    caso = avaliar(teste[0].iloc[[0]], carregar_modelos()["knn"])[0]
    assert caso.real is None and caso.original.acertou is None and caso.otimizado.acertou is None
    assert caso.situacao == "Diagnóstico real não informado"


@pytest.mark.parametrize("chave", list(SITUACOES))
def test_cada_situacao_tem_resumo(chave):
    real, original, otimizado = chave
    caso = Caso(real, Resultado(original, 0.5, 0.5, original == real), Resultado(otimizado, 0.5, 0.4, otimizado == real))
    assert caso.situacao == SITUACOES[chave] and resumir(caso)
    sem_real = Caso(None, Resultado(original, 0.5, 0.5, None), Resultado(otimizado, 0.5, 0.4, None))
    assert ("discordam" in resumir(sem_real)) == (original != otimizado)


def test_rotulos_e_numeros_em_portugues(teste):
    nomes = [rotulo(c) for c in teste[0].columns]
    assert len(set(nomes)) == 30 and "Pontos côncavos (pior valor)" in nomes
    assert numero(1234.5, 2) == "1.234,50" and porcentagem(0.1436, 2) == "14,36%"
