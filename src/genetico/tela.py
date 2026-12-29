"""Janela com a evolução do algoritmo genético. Único arquivo que usa o Pygame.

A janela só lê os estados já calculados; não interfere no algoritmo.
"""

import math
from pathlib import Path

import pygame

from genetico.espaco import ESPACOS, NOMES, como_dicionario

LARGURA, ALTURA = 1100, 700
FUNDO, PAINEL, BORDA = (18, 24, 33), (27, 35, 48), (58, 70, 89)
TEXTO, SUAVE = (232, 237, 243), (150, 163, 181)
MELHOR, MEDIA, ORIGINAL = (94, 200, 140), (106, 163, 240), (240, 178, 90)
VELOCIDADES = (0.5, 1, 2, 4, 8, 15, 30)  # gerações por segundo

AREA_FITNESS = pygame.Rect(20, 70, 520, 390)
AREA_POPULACAO = pygame.Rect(560, 70, 520, 390)
AREA_RESUMO = pygame.Rect(20, 480, 1060, 160)


def _formatar(valor):
    if valor is None:
        return "nenhum"
    return f"{valor:g}".replace(".", ",") if isinstance(valor, float) else str(valor)


def _decimal(valor, casas=4):
    return f"{valor:.{casas}f}".replace(".", ",")


def _misturar(cor_a, cor_b, proporcao):
    return tuple(round(a + (b - a) * proporcao) for a, b in zip(cor_a, cor_b))


class Tela:
    def __init__(self, modelo, titulo, fitness_original, geracoes):
        pygame.init()
        pygame.display.set_caption(f"Algoritmo genético: {NOMES[modelo]}")
        self.superficie = pygame.display.set_mode((LARGURA, ALTURA))
        self.relogio = pygame.time.Clock()
        self.fontes = {t: pygame.font.SysFont("helveticaneue,arial,dejavusans", t) for t in (14, 16, 20, 24)}
        self.modelo, self.titulo = modelo, titulo
        self.fitness_original, self.geracoes = fitness_original, geracoes
        self.pausado, self.velocidade = False, 1
        self.aviso = ""

    def tratar_eventos(self, pasta_das_imagens, nome_da_imagem):
        """Devolve False quando a janela deve fechar."""
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                return False
            if evento.type != pygame.KEYDOWN:
                continue
            if evento.key == pygame.K_ESCAPE:
                return False
            if evento.key == pygame.K_SPACE:
                self.pausado = not self.pausado
            elif evento.key == pygame.K_UP:
                self.velocidade = min(self.velocidade + 1, len(VELOCIDADES) - 1)
            elif evento.key == pygame.K_DOWN:
                self.velocidade = max(self.velocidade - 1, 0)
            elif evento.key == pygame.K_s:
                self.aviso = f"Imagem salva: {self.salvar(pasta_das_imagens, nome_da_imagem).name}"
        return True

    def salvar(self, pasta, nome):
        pasta = Path(pasta)
        pasta.mkdir(parents=True, exist_ok=True)
        caminho = pasta / f"{nome}.png"
        pygame.image.save(self.superficie, str(caminho))
        return caminho

    @property
    def intervalo(self):
        return 1 / VELOCIDADES[self.velocidade]

    def _texto(self, texto, posicao, tamanho=16, cor=TEXTO, ancora="topleft"):
        imagem = self.fontes[tamanho].render(texto, True, cor)
        return self.superficie.blit(imagem, imagem.get_rect(**{ancora: posicao}))

    def _painel(self, area, titulo):
        pygame.draw.rect(self.superficie, PAINEL, area, border_radius=8)
        pygame.draw.rect(self.superficie, BORDA, area, 1, border_radius=8)
        self._texto(titulo, (area.x + 16, area.y + 12), 20)
        return pygame.Rect(area.x + 66, area.y + 76, area.width - 90, area.height - 126)

    def _desenhar_fitness(self, estados):
        grafico = self._painel(AREA_FITNESS, "Evolução da fitness")
        melhores = [e.avaliacao_do_melhor.fitness for e in estados]
        medias = [e.fitness_media for e in estados]
        valores = melhores + medias + [self.fitness_original]
        # O eixo cresce com a execução: o máximo de gerações raramente é atingido.
        limite = min(self.geracoes, max(15, estados[-1].geracao))
        folga = max((max(valores) - min(valores)) * 0.08, 0.002)
        minimo, maximo = min(valores) - folga, max(valores) + folga

        def ponto(geracao, valor):
            x = grafico.x + grafico.width * geracao / max(limite, 1)
            return x, grafico.bottom - grafico.height * (valor - minimo) / (maximo - minimo)

        for i in range(5):
            valor = minimo + (maximo - minimo) * i / 4
            y = ponto(0, valor)[1]
            pygame.draw.line(self.superficie, BORDA, (grafico.x, y), (grafico.right, y))
            self._texto(_decimal(valor, 3), (grafico.x - 8, y), 14, SUAVE, "midright")
        for geracao in range(0, limite + 1, max(1, limite // 5)):
            self._texto(str(geracao), (ponto(geracao, minimo)[0], grafico.bottom + 6), 14, SUAVE, "midtop")
        self._texto("Geração", (grafico.centerx, grafico.bottom + 24), 14, SUAVE, "midtop")

        y = ponto(0, self.fitness_original)[1]
        for x in range(grafico.x, grafico.right, 12):
            pygame.draw.line(self.superficie, ORIGINAL, (x, y), (min(x + 6, grafico.right), y), 2)
        for serie, cor in ((medias, MEDIA), (melhores, MELHOR)):
            pontos = [ponto(e.geracao, valor) for e, valor in zip(estados, serie)]
            if len(pontos) > 1:
                pygame.draw.lines(self.superficie, cor, False, pontos, 3)
            for p in pontos if len(pontos) <= 40 else pontos[-1:]:
                pygame.draw.circle(self.superficie, cor, p, 4)

        x = grafico.x
        for nome, cor in (("Melhor", MELHOR), ("Média", MEDIA), ("Modelo original", ORIGINAL)):
            pygame.draw.circle(self.superficie, cor, (x + 5, AREA_FITNESS.y + 54), 5)
            x = self._texto(nome, (x + 16, AREA_FITNESS.y + 54), 14, SUAVE, "midleft").right + 20

    def _desenhar_populacao(self, estado):
        grafico = self._painel(AREA_POPULACAO, "População atual")
        gene_x, gene_y = ESPACOS[self.modelo][0], ESPACOS[self.modelo][-1]
        log = getattr(gene_x, "log", False)

        def escala(valor):
            return math.log10(valor) if log else valor

        def ponto(individuo):
            inicio, fim = escala(gene_x.minimo), escala(gene_x.maximo)
            x = (escala(individuo[0]) - inicio) / (fim - inicio)
            y = (individuo[-1] - gene_y.minimo) / (gene_y.maximo - gene_y.minimo)
            return grafico.x + grafico.width * x, grafico.bottom - grafico.height * y

        for limiar in (0.2, 0.35, 0.5, 0.65, 0.8):
            y = ponto((gene_x.minimo, limiar))[1]
            pygame.draw.line(self.superficie, BORDA, (grafico.x, y), (grafico.right, y))
            self._texto(_decimal(limiar, 2), (grafico.x - 8, y), 14, SUAVE, "midright")
        for valor in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0) if log else (1, 11, 21, 31):
            x = ponto((valor, 0.2))[0]
            self._texto(_formatar(valor), (x, grafico.bottom + 6), 14, SUAVE, "midtop")
        eixo = f"{gene_x.nome} (escala log)" if log else gene_x.nome
        self._texto(eixo, (grafico.centerx, grafico.bottom + 24), 14, SUAVE, "midtop")

        fitness = [a.fitness for a in estado.avaliacoes]
        # Piso relativo à melhor fitness: um único indivíduo muito ruim não apaga as diferenças.
        teto = max(fitness)
        piso = max(min(fitness), teto - 0.05)
        for individuo, valor in sorted(zip(estado.populacao, fitness), key=lambda par: par[1]):
            proporcao = 1.0 if teto == piso else max(0.0, (valor - piso) / (teto - piso))
            cor = _misturar((196, 82, 92), MELHOR, proporcao)
            pygame.draw.circle(self.superficie, cor, ponto(individuo), 8)
            pygame.draw.circle(self.superficie, FUNDO, ponto(individuo), 8, 1)
        pygame.draw.circle(self.superficie, TEXTO, ponto(estado.melhor), 13, 2)
        self._texto(
            "Vertical: limiar · cor: fitness (vermelho pior, verde melhor) · círculo: melhor",
            (AREA_POPULACAO.x + 16, AREA_POPULACAO.y + 54), 14, SUAVE, "midleft",
        )

    def _desenhar_resumo(self, estados, terminou):
        estado = estados[-1]
        pygame.draw.rect(self.superficie, PAINEL, AREA_RESUMO, border_radius=8)
        pygame.draw.rect(self.superficie, BORDA, AREA_RESUMO, 1, border_radius=8)
        melhor = estado.avaliacao_do_melhor
        x, y = AREA_RESUMO.x + 16, AREA_RESUMO.y + 14
        fim = " (fim)" if terminou else ""
        ultima_melhora = next(
            e.geracao for e in estados if e.avaliacao_do_melhor.fitness == melhor.fitness
        )
        self._texto(
            f"Geração {estado.geracao} de até {self.geracoes}{fim} · "
            f"sem melhora há {estado.geracao - ultima_melhora}",
            (x, y), 20,
        )
        numeros = (
            ("Fitness", _decimal(melhor.fitness)),
            ("Ganho sobre o original", f"{melhor.fitness - self.fitness_original:+.4f}".replace(".", ",")),
            ("Recall", _decimal(melhor.recall)),
            ("F1", _decimal(melhor.f1)),
            ("Diversidade", f"{estado.diversidade:.0%}"),
            ("Avaliações", str(estado.avaliacoes_feitas)),
        )
        for i, (nome, valor) in enumerate(numeros):
            self._texto(nome, (x + i * 172, y + 38), 14, SUAVE)
            self._texto(valor, (x + i * 172, y + 56), 24)
        genes = como_dicionario(self.modelo, estado.melhor)
        texto = "   ".join(f"{nome} = {_formatar(valor)}" for nome, valor in genes.items())
        self._texto(f"Melhor indivíduo:   {texto}", (x, y + 104), 16)

    def desenhar(self, estados, terminou=False):
        self.superficie.fill(FUNDO)
        self._texto(self.titulo, (20, 22), 24)
        if estados:
            self._desenhar_fitness(estados)
            self._desenhar_populacao(estados[-1])
            self._desenhar_resumo(estados, terminou)
        else:
            self._texto("Avaliando a população inicial...", (LARGURA / 2, ALTURA / 2), 20, SUAVE, "center")
        ritmo = "pausado" if self.pausado else f"{_formatar(float(VELOCIDADES[self.velocidade]))} por segundo"
        ajuda = f"Espaço: pausa    Setas cima/baixo: gerações ({ritmo})    S: salvar imagem    Esc: sair"
        self._texto(ajuda, (20, 664), 16, SUAVE)
        self._texto(self.aviso, (LARGURA - 20, 664), 16, MELHOR, "topright")
        pygame.display.flip()

    def esperar_quadro(self):
        self.relogio.tick(30)

    def fechar(self):
        pygame.quit()
