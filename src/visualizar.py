"""Mostra o algoritmo genético ao vivo, em uma janela do Pygame.

    python src/visualizar.py --modelo knn --experimento A --semente 1

Teclas: espaço pausa, setas mudam a velocidade, S salva uma imagem, Esc sai.
Usa a mesma configuração de src/otimizar.py e não altera os resultados salvos.
"""

import argparse
import threading
import time
from pathlib import Path

from genetico.algoritmo import evoluir
from genetico.dados import dados_de_desenvolvimento
from genetico.entrega import PASTA_DE_RESULTADOS
from genetico.espaco import ESPACOS, NOMES, criar_modelo_original
from genetico.fitness import avaliar_modelo, criar_particoes
from otimizar import CONFIGURACAO_PADRAO, criar_configuracao, ler_configuracao


class Execucao(threading.Thread):
    """Roda o algoritmo em segundo plano e guarda os estados já calculados."""

    def __init__(self, *argumentos):
        super().__init__(daemon=True)
        self.argumentos = argumentos
        self.estados = []
        self.erro = None
        self.cancelar = threading.Event()

    def run(self):
        try:
            for estado in evoluir(*self.argumentos):
                self.estados.append(estado)
                if self.cancelar.is_set():
                    return
        except Exception as erro:  # repassado à janela principal
            self.erro = erro


def mostrar(tela, execucao, nome_da_imagem, fechar_no_fim=False):
    """Exibe os estados no ritmo escolhido. Devolve o último estado mostrado."""
    exibidos, proxima = 0, 0.0
    pasta_das_imagens = PASTA_DE_RESULTADOS / "prints" / "avulsos"
    while tela.tratar_eventos(pasta_das_imagens, nome_da_imagem):
        # A ordem importa: ler `ativa` antes evita perder o último estado.
        ativa, disponiveis = execucao.is_alive(), len(execucao.estados)
        if execucao.erro:
            raise execucao.erro
        if not tela.pausado and exibidos < disponiveis and time.monotonic() >= proxima:
            exibidos += 1
            proxima = time.monotonic() + tela.intervalo
        terminou = not ativa and exibidos == disponiveis
        tela.desenhar(execucao.estados[:exibidos], terminou)
        if terminou and fechar_no_fim:
            break
        tela.esperar_quadro()
    execucao.cancelar.set()
    return execucao.estados[exibidos - 1] if exibidos else None


def main(argumentos=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modelo", choices=list(ESPACOS), default="knn")
    parser.add_argument("--experimento", choices=["A", "B", "C"], default="A")
    parser.add_argument("--config", type=Path, default=CONFIGURACAO_PADRAO)
    parser.add_argument("--semente", type=int, default=1)
    parser.add_argument("--nucleos", type=int, default=2)
    opcoes = parser.parse_args(argumentos)

    try:
        from genetico.tela import Tela
    except ModuleNotFoundError as erro:
        if erro.name != "pygame":
            raise
        parser.error("o Pygame não está instalado. Rode: pip install -r requirements-dev.txt")

    configuracao = criar_configuracao(ler_configuracao(caminho=opcoes.config), opcoes.experimento)
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    original = avaliar_modelo(*criar_modelo_original(opcoes.modelo), x, y, particoes)

    titulo = f"{NOMES[opcoes.modelo]} · experimento {opcoes.experimento} · semente {opcoes.semente}"
    nome_da_imagem = f"tela_{opcoes.modelo}_{opcoes.experimento}_{opcoes.semente}"
    tela = Tela(opcoes.modelo, titulo, original.fitness, configuracao.geracoes)
    execucao = Execucao(opcoes.modelo, x, y, particoes, configuracao, opcoes.semente, opcoes.nucleos)
    execucao.start()
    try:
        mostrar(tela, execucao, nome_da_imagem)
    finally:
        tela.fechar()


if __name__ == "__main__":
    main()
