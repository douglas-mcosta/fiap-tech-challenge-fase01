"""Tela "Executar o algoritmo": roda o algoritmo genético e mostra cada geração.

É uma demonstração. Usa o mesmo código de src/otimizar.py, mas não altera os
resultados salvos nem o modelo usado no diagnóstico.
"""

import json
from dataclasses import asdict

import pandas as pd
import streamlit as st

import graficos
from genetico.algoritmo import Configuracao
from genetico.dados import dados_de_desenvolvimento
from genetico.espaco import NOMES, como_dicionario, criar_modelo_original
from genetico.fitness import avaliar_modelo, criar_particoes
from resultados import GENES, GENETICO, NO_GENETICO, tabela
from src.diagnostico.rotulos import numero, porcentagem
from src.monitoring.logger import log_ga_experiment
from visualizar import Execucao

EXPERIMENTOS = {
    "A": "A: referência",
    "B": "B: população maior",
    "C": "C: mutação maior",
    "livre": "Personalizado",
}
VELOCIDADES = {"Lenta": 1.5, "Normal": 0.7, "Rápida": 0.3}  # segundos por geração
EIXO_DA_POPULACAO = {"regressao_logistica": "C", "knn": "n_neighbors"}


@st.cache_resource(show_spinner="Preparando os dados...")
def preparar(nome):
    """Dados de desenvolvimento, partições da validação cruzada e avaliação do modelo original."""
    x, y = dados_de_desenvolvimento()
    particoes = criar_particoes(x, y)
    return x, y, particoes, avaliar_modelo(*criar_modelo_original(nome), x, y, particoes)


@st.cache_data
def oficiais():
    """Configuração, vencedores e execuções dos experimentos do relatório."""
    config, melhores = (
        json.loads((GENETICO / arquivo).read_text(encoding="utf-8")) for arquivo in ("config.json", "melhores.json")
    )
    return config, melhores["modelos"], pd.read_csv(GENETICO / "execucoes.csv")


def valor_do_gene(valor):
    return "nenhum" if valor is None else str(valor).replace(".", ",")


def escolher_parametros(nome, bloqueado):
    """Devolve (experimento, configuração, semente). Começa pela execução vencedora do relatório."""
    config, vencedores, _ = oficiais()
    opcoes = list(EXPERIMENTOS)
    esquerda, direita, ritmo = st.columns(3)
    experimento = esquerda.selectbox(
        "Experimento", opcoes, index=opcoes.index(vencedores[nome]["experimento"]), format_func=EXPERIMENTOS.get,
        key=f"experimento_{nome}", disabled=bloqueado,
    )
    semente = direita.number_input(
        "Semente", 1, 9999, vencedores[nome]["semente"], key=f"semente_{nome}", disabled=bloqueado,
        help="Define os sorteios. A mesma semente repete a mesma evolução. O relatório usa de 1 a 5.",
    )
    ritmo.select_slider("Velocidade da exibição", list(VELOCIDADES), "Normal", key="velocidade", disabled=bloqueado)
    if experimento != "livre":
        configuracao = Configuracao(
            geracoes=config["geracoes"], paciencia=config["paciencia"], **config["experimentos"][experimento]
        )
        st.caption(
            f"População de {configuracao.populacao}, mutação de {porcentagem(configuracao.taxa_de_mutacao, 0)}, "
            f"até {configuracao.geracoes} gerações, com parada após {configuracao.paciencia} sem melhora."
        )
        return experimento, configuracao, int(semente)

    a, b, c, d = st.columns(4)
    populacao = a.slider("População", 6, 60, 20, 2, key="populacao", disabled=bloqueado,
                         help="Configurações de modelo em cada geração.")
    mutacao = b.slider("Mutação (%)", 0, 50, 10, 5, key="mutacao", disabled=bloqueado,
                       help="Chance de cada gene mudar ao criar um filho.")
    geracoes = c.slider("Limite de gerações", 1, 130, 130, key="geracoes", disabled=bloqueado)
    paciencia = d.slider("Parar após quantas sem melhora", 1, 20, 5, key="paciencia", disabled=bloqueado)
    return experimento, Configuracao(populacao, mutacao / 100, geracoes, paciencia), int(semente)


def iniciar(nome, experimento, configuracao, semente, dados):
    """Chamada no clique. Não pode escrever na tela: isso deslocaria as abas e voltaria para a primeira."""
    x, y, particoes, original = dados
    execucao = Execucao(nome, x, y, particoes, configuracao, semente)
    execucao.start()
    st.session_state["execucao_ga"] = {
        "execucao": execucao, "nome": nome, "experimento": experimento, "configuracao": configuracao,
        "semente": semente, "original": original, "exibidos": 0, "andando": True, "interrompida": False,
    }


def parar():
    rodada = st.session_state["execucao_ga"]
    rodada["execucao"].cancelar.set()
    rodada.update(andando=False, interrompida=True)


def registrar(rodada, estados):
    log_ga_experiment(
        experiment_id=f"app-{rodada['experimento']}-semente-{rodada['semente']}",
        model_name=rodada["nome"],
        ga_config=asdict(rodada["configuracao"]),
        best_fitness=estados[-1].avaliacao_do_melhor.fitness,
        duration_seconds=sum(e.segundos for e in estados),
        best_params=como_dicionario(rodada["nome"], estados[-1].melhor),
    )


def dados_da_populacao(nome, estado):
    """Uma linha por indivíduo distinto, com a quantidade de cópias."""
    linhas = {}
    for individuo, avaliacao in zip(estado.populacao, estado.avaliacoes):
        linha = linhas.setdefault(individuo, {
            **como_dicionario(nome, individuo), "fitness": avaliacao.fitness, "copias": 0,
            "melhor": individuo == estado.melhor,
        })
        linha["copias"] += 1
    return pd.DataFrame(linhas.values())


def desenhar(rodada, estados):
    """Indicadores, gráficos e melhor configuração até o último dos `estados`."""
    nome, original, atual = rodada["nome"], rodada["original"], estados[-1]
    melhor = atual.avaliacao_do_melhor
    colunas = st.columns(5)
    colunas[0].metric("Geração", atual.geracao)
    for coluna, rotulo, valor, referencia in (
        (colunas[1], "Melhor fitness", melhor.fitness, original.fitness),
        (colunas[2], "Recall", melhor.recall, original.recall),
        (colunas[3], "F1", melhor.f1, original.f1),
    ):
        coluna.metric(rotulo, numero(valor))
        coluna.caption(f"Original: {numero(referencia)}")
    colunas[4].metric("Configurações testadas", atual.avaliacoes_feitas)

    evolucao, populacao = st.columns(2)
    with evolucao:
        st.markdown("**Evolução da fitness**")
        dados = pd.DataFrame({
            "geracao": [e.geracao for e in estados],
            "melhor": [e.avaliacao_do_melhor.fitness for e in estados],
            "media": [e.fitness_media for e in estados],
        })
        st.altair_chart(graficos.execucao_ao_vivo(dados, original.fitness), use_container_width=True)
    with populacao:
        st.markdown("**População atual**")
        eixo = EIXO_DA_POPULACAO[nome]
        st.altair_chart(
            graficos.populacao(dados_da_populacao(nome, atual), eixo, GENES[eixo], original.fitness),
            use_container_width=True,
        )
        st.caption("Cada ponto é uma configuração; mais escuro é melhor. O anel laranja marca a melhor até aqui.")
    genes = " · ".join(
        f"{GENES[g]}: **{valor_do_gene(v)}**" for g, v in como_dicionario(nome, atual.melhor).items()
    )
    st.markdown(f"Melhor configuração até aqui: {genes}")


def concluir(rodada, estados):
    """Mensagem final, com a conferência contra o relatório quando a execução é uma das oficiais."""
    ultimo, configuracao = estados[-1], rodada["configuracao"]
    if rodada["interrompida"]:
        st.warning(f"Execução interrompida na geração {ultimo.geracao}.")
        return
    limite = ultimo.geracao >= configuracao.geracoes
    motivo = "chegou ao limite" if limite else f"ficou {configuracao.paciencia} gerações sem melhorar"
    ganho = ultimo.avaliacao_do_melhor.fitness - rodada["original"].fitness
    comparacao = f"{numero(ganho)} acima do modelo original" if ganho > 0 else "igual à do modelo original"
    st.success(f"O algoritmo parou na geração {ultimo.geracao}, porque {motivo}. A melhor fitness ficou {comparacao}.")

    _, _, execucoes = oficiais()
    oficial = execucoes[
        (execucoes["modelo"] == rodada["nome"])
        & (execucoes["experimento"] == rodada["experimento"])
        & (execucoes["semente"] == rodada["semente"])
    ]
    if len(oficial):
        linha = oficial.iloc[0]
        iguais = (
            json.loads(linha["genes"]) == como_dicionario(rodada["nome"], ultimo.melhor)
            and abs(linha["fitness"] - ultimo.avaliacao_do_melhor.fitness) < 1e-9
        )
        if iguais:
            st.info("Esta é uma das 30 execuções do relatório, e o resultado foi **idêntico** ao salvo.")
        else:
            st.warning("Esta é uma das 30 execuções do relatório, mas o resultado foi diferente do salvo. "
                       "Isso pode acontecer com outras versões das bibliotecas.")


def tabela_das_geracoes(estados):
    with st.expander("Ver todas as gerações"):
        tabela([
            {
                "Geração": e.geracao,
                "Melhor fitness": numero(e.avaliacao_do_melhor.fitness),
                "Fitness média": numero(e.fitness_media),
                "Indivíduos distintos": porcentagem(e.diversidade, 0),
                "Configurações testadas": e.avaliacoes_feitas,
            }
            for e in estados
        ])


def acompanhar():
    """Um passo da exibição: avança uma geração por atualização enquanto houver novas."""
    rodada = st.session_state["execucao_ga"]
    execucao = rodada["execucao"]
    # A ordem importa: ler `ativa` antes evita perder o último estado.
    ativa, disponiveis = execucao.is_alive(), len(execucao.estados)
    if execucao.erro:
        rodada["andando"] = False
        st.error(f"A execução falhou: {execucao.erro}")
        return
    if rodada["andando"]:
        rodada["exibidos"] = min(rodada["exibidos"] + 1, disponiveis)
        if not ativa and rodada["exibidos"] == disponiveis:
            rodada["andando"] = False
            registrar(rodada, execucao.estados)
            st.rerun()  # desliga a atualização automática e libera os controles
    estados = execucao.estados[: rodada["exibidos"]]
    if not estados:
        st.info("Calculando a primeira geração..." if rodada["andando"] else "Execução interrompida antes da primeira geração.")
        return

    livre = f" · população {rodada['configuracao'].populacao}" if rodada["experimento"] == "livre" else ""
    st.subheader(
        f"{NOMES[rodada['nome']]} · {EXPERIMENTOS[rodada['experimento']]}{livre} · semente {rodada['semente']}"
    )
    if rodada["andando"]:
        desenhar(rodada, estados)
        return
    concluir(rodada, estados)
    vistos = estados
    if len(estados) > 1:
        ultima = estados[-1].geracao
        ver = st.slider("Rever a geração", 0, ultima, ultima, key=f"rever_{id(execucao)}")
        vistos = estados[: ver + 1]
    desenhar(rodada, vistos)
    tabela_das_geracoes(estados)


def mostrar(modelo):
    nome = NO_GENETICO[modelo]
    st.markdown(
        "Rode o algoritmo genético e acompanhe cada geração. Ele combina e modifica configurações do modelo "
        "para achar a que melhor equilibra recall e F1. Para trocar o modelo, use o menu lateral."
    )
    rodada = st.session_state.get("execucao_ga")
    andando = bool(rodada and rodada["andando"])
    parametros = escolher_parametros(nome, andando)
    executar, interromper, _ = st.columns([1, 1, 3])
    executar.button(
        "Executar", type="primary", key="executar_ga", disabled=andando, use_container_width=True,
        on_click=iniciar, args=(nome, *parametros, preparar(nome)),
    )
    interromper.button("Parar", key="parar_ga", disabled=not andando, use_container_width=True, on_click=parar)
    st.caption(
        "É uma demonstração com os 455 registros de desenvolvimento, sem usar o teste. "
        "Não muda os resultados do relatório nem o modelo de diagnóstico."
    )
    if rodada:
        intervalo = VELOCIDADES[st.session_state["velocidade"]] if andando else None
        st.fragment(acompanhar, run_every=intervalo)()
