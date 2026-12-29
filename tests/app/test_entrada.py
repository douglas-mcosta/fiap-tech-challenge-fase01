import numpy as np
import pytest

from src.baseline.data_loader import CAMINHO_DATASET_PADRAO, carregar_dataset
from src.diagnostico.entrada import ler_csv, validar

X, Y = carregar_dataset()


def test_base_do_projeto_e_aceita():
    tabela, erro = ler_csv(CAMINHO_DATASET_PADRAO.read_bytes())
    resultado = validar(tabela, X)
    assert erro is None and resultado.erros == [] and resultado.avisos == []
    assert np.allclose(resultado.dados, X) and list(resultado.dados.columns) == list(X.columns)
    assert resultado.reais == [bool(v) for v in Y]


def test_sem_diagnosis_o_real_fica_vazio():
    embaralhada = X.head(3)[X.columns[::-1]]
    resultado = validar(embaralhada, X)
    assert resultado.reais == [None] * 3 and np.allclose(resultado.dados, X.head(3))


def test_diagnosis_aceita_vazio_e_recusa_outros_valores():
    assert validar(X.head(3).assign(diagnosis=["m", None, "B"]), X).reais == [True, None, False]
    erro = validar(X.head(2).assign(diagnosis=["M", "talvez"]), X)
    assert erro.dados is None and "linha 2" in erro.erros[0]


def test_colunas_ausentes_sao_citadas():
    resultado = validar(X.head(1).drop(columns=["area_mean"]), X)
    assert resultado.dados is None and "area_mean" in resultado.erros[0]


@pytest.mark.parametrize("valor, trecho", [("abc", "inválido"), (None, "vazio"), (np.inf, "inválido"), (-1, "negativo")])
def test_valores_invalidos_impedem_a_analise(valor, trecho):
    tabela = X.head(2).astype(object).copy()
    tabela.iloc[1, tabela.columns.get_loc("radius_mean")] = valor
    resultado = validar(tabela, X)
    assert resultado.dados is None
    assert trecho in resultado.erros[0] and "Raio (média)" in resultado.erros[0] and "linha 2" in resultado.erros[0]


def test_fora_da_faixa_so_avisa():
    resultado = validar(X.head(1).assign(radius_mean=X["radius_mean"].max() * 2), X)
    assert resultado.dados is not None and "fora da faixa" in resultado.avisos[0]


@pytest.mark.parametrize("conteudo", [b"", b"a,b\n", b"\xff\xfe\x00\x81", b'a,b\n1,2\n1,2,3,4\n'])
def test_csv_ruim_vira_mensagem(conteudo):
    tabela, erro = ler_csv(conteudo)
    assert tabela is None and erro
