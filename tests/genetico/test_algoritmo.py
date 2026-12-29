import subprocess
import sys

import pytest
from sklearn.dummy import DummyClassifier

from genetico.algoritmo import Configuracao, evoluir
from genetico.dados import dados_de_desenvolvimento
from genetico.espaco import ESPACOS, INDIVIDUOS_ORIGINAIS, criar_modelo_original
from genetico.fitness import avaliar_modelo, criar_particoes

PEQUENA = Configuracao(populacao=8, taxa_de_mutacao=0.2, geracoes=5, paciencia=5)


@pytest.fixture(scope="module")
def problema():
    x, y = dados_de_desenvolvimento()
    return x, y, criar_particoes(x, y, repeticoes=1)


def test_prever_sempre_maligno_perde_para_os_originais():
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    sempre_maligno = avaliar_modelo(
        DummyClassifier(strategy="constant", constant=1), 0.5, x, y, particoes
    )
    assert sempre_maligno.recall == 1.0
    esperados = {"regressao_logistica": 0.962, "knn": 0.933}
    for modelo, esperado in esperados.items():
        original = avaliar_modelo(*criar_modelo_original(modelo), x, y, particoes)
        assert original.fitness == pytest.approx(esperado, abs=0.001)
        assert original.fitness > sempre_maligno.fitness


@pytest.mark.parametrize("modelo", list(ESPACOS))
def test_mesma_semente_mesmo_resultado_com_qualquer_numero_de_nucleos(modelo, problema):
    def historico(semente, nucleos):
        return [
            (e.populacao, e.avaliacoes, e.melhor)
            for e in evoluir(modelo, *problema, PEQUENA, semente, nucleos)
        ]

    um_nucleo = historico(7, 1)
    assert um_nucleo == historico(7, 1) == historico(7, 2)
    assert um_nucleo[0][0] != historico(8, 1)[0][0]


@pytest.mark.parametrize("modelo", list(ESPACOS))
def test_melhor_fitness_nunca_piora(modelo, problema):
    estados = list(evoluir(modelo, *problema, PEQUENA, semente=3))
    assert INDIVIDUOS_ORIGINAIS[modelo] in estados[0].populacao
    maximos = [max(a.fitness for a in e.avaliacoes) for e in estados]
    assert maximos == sorted(maximos)
    for estado, maximo in zip(estados, maximos):
        assert estado.avaliacao_do_melhor.fitness == maximo
        assert len(estado.populacao) == PEQUENA.populacao


def test_para_quando_nao_ha_melhora(problema):
    configuracao = Configuracao(populacao=4, taxa_de_mutacao=0.0, geracoes=50, paciencia=2)
    estados = list(evoluir("regressao_logistica", *problema, configuracao, semente=0))
    assert len(estados) < 51
    ultimos = [e.avaliacao_do_melhor.fitness for e in estados[-3:]]
    assert ultimos[0] == ultimos[-1]


def test_algoritmo_nao_depende_do_pygame():
    codigo = (
        "import sys; sys.modules['pygame'] = None; sys.path.insert(0, 'src');"
        "import genetico.algoritmo, genetico.entrega, otimizar, comparar"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


def test_execucoes_em_paralelo_dao_o_mesmo_resultado():
    from otimizar import ler_configuracao, rodar

    config = ler_configuracao(rapido=True)
    (historico_1, finais_1, _), (historico_2, finais_2, _) = rodar(config, 1), rodar(config, 3)
    assert historico_1.drop(columns="segundos").equals(historico_2.drop(columns="segundos"))
    assert finais_1.drop(columns="segundos").equals(finais_2.drop(columns="segundos"))
