import os

import pytest

os.environ["SDL_VIDEODRIVER"] = "dummy"  # janela sem tela, para rodar em qualquer lugar
pygame = pytest.importorskip("pygame")

import visualizar
from genetico.algoritmo import Configuracao, evoluir
from genetico.dados import dados_de_desenvolvimento
from genetico.espaco import ESPACOS
from genetico.fitness import criar_particoes
from genetico.tela import VELOCIDADES, Tela

PEQUENA = Configuracao(populacao=6, taxa_de_mutacao=0.3, geracoes=3)


def pressionar(tecla):
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=tecla))


@pytest.fixture(params=list(ESPACOS))
def problema(request):
    x, y = dados_de_desenvolvimento()
    return request.param, x, y, criar_particoes(x, y, repeticoes=1), PEQUENA, 5


def test_janela_nao_altera_o_resultado(problema):
    sem_janela = list(evoluir(*problema))
    tela = Tela(problema[0], "teste", 0.95, PEQUENA.geracoes)
    tela.velocidade = len(VELOCIDADES) - 1
    execucao = visualizar.Execucao(*problema)
    execucao.start()
    ultimo = visualizar.mostrar(tela, execucao, "teste", fechar_no_fim=True)
    tela.fechar()
    assert (ultimo.populacao, ultimo.melhor) == (sem_janela[-1].populacao, sem_janela[-1].melhor)
    assert len(execucao.estados) == len(sem_janela)


def test_teclas(tmp_path):
    tela = Tela("knn", "teste", 0.95, 3)
    for tecla in (pygame.K_SPACE, pygame.K_UP, pygame.K_s):
        pressionar(tecla)
    assert tela.tratar_eventos(tmp_path, "imagem")
    assert tela.pausado and tela.velocidade == 2 and (tmp_path / "imagem.png").exists()
    pressionar(pygame.K_ESCAPE)
    assert not tela.tratar_eventos(tmp_path, "imagem")
    tela.fechar()


def test_erro_do_algoritmo_chega_a_janela(problema, monkeypatch):
    def quebrar(*_):
        raise RuntimeError("falha simulada")

    monkeypatch.setattr(visualizar, "evoluir", quebrar)
    tela = Tela(problema[0], "teste", 0.95, 3)
    execucao = visualizar.Execucao(*problema)
    execucao.start()
    with pytest.raises(RuntimeError, match="falha simulada"):
        visualizar.mostrar(tela, execucao, "teste", fechar_no_fim=True)
    tela.fechar()
