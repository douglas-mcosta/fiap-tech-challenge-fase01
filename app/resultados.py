"""Tela "Resultados técnicos": dashboard dos modelos, do algoritmo genético e do uso do app."""

import json

import pandas as pd
import streamlit as st

import graficos
from analisar import recursos
from src.baseline.data_loader import RAIZ_PROJETO
from src.diagnostico.caso import NOMES
from src.diagnostico.painel import contar_erros, curva_do_limiar, evolucao, indicadores, resumir_uso
from src.diagnostico.rotulos import numero, porcentagem
from src.gerar_artefatos import gerar
from src.llm.evaluator import run_llm_quality_evaluation
from src.monitoring.logger import load_recent_events

RESULTADOS = RAIZ_PROJETO / "results"
GENETICO = RAIZ_PROJETO / "experimentos" / "genetico"
NO_GENETICO = {"logistic_regression": "regressao_logistica", "knn": "knn"}
VERSOES = {
    "fase1_teste": "Entregue na Fase 1 (341 de treino)",
    "original_teste": "Original (455 de treino)",
    "otimizado_teste": "Otimizado (455 de treino)",
}
GENES = {
    "C": "C (regularização)",
    "penalty": "Penalidade",
    "class_weight": "Peso das classes",
    "n_neighbors": "Número de vizinhos",
    "weights": "Peso dos vizinhos",
    "p": "Distância (p)",
    "threshold": "Limiar de decisão",
    "limiar": "Limiar de decisão",
}
EVENTOS = {"model_inference": "Previsão", "llm_interpretation": "Explicação", "ga_experiment": "Experimento"}


ARQUIVOS = {  # arquivo de experimentos/genetico -> comando que o gera
    "config.json": "python src/otimizar.py",
    "resumo.csv": "python src/otimizar.py",
    "historico.csv": "python src/otimizar.py",
    "melhores.json": "python src/otimizar.py",
    "validacao_aninhada.json": "python src/validar_aninhado.py",
}
CORES_DA_SITUACAO = {"Melhorou": "green", "Piorou": "red", "Igual": "gray"}


def ler_json(caminho):
    return json.loads(caminho.read_text(encoding="utf-8"))


@st.cache_data(show_spinner="Carregando os resultados...")
def carregar():
    """Comparação, avaliação das explicações e arquivos do algoritmo genético (None se faltar)."""
    if not (RESULTADOS / "comparison.json").exists():
        gerar()
    if not (RESULTADOS / "llm_evaluation.json").exists():
        run_llm_quality_evaluation()
    genetico = {}
    for nome in ARQUIVOS:
        caminho = GENETICO / nome
        ler = ler_json if nome.endswith("json") else pd.read_csv
        genetico[nome] = ler(caminho) if caminho.exists() else None
    return ler_json(RESULTADOS / "comparison.json"), ler_json(RESULTADOS / "llm_evaluation.json"), genetico


def disponiveis(genetico, *nomes):
    """Os arquivos pedidos ou, se faltar algum, None e um aviso com o comando que o gera."""
    faltando = [n for n in nomes if genetico[n] is None]
    if faltando:
        comandos = " e ".join(f"`{c}`" for c in dict.fromkeys(ARQUIVOS[n] for n in faltando))
        st.info(f"Dados indisponíveis: {', '.join(faltando)}. Para gerar, execute {comandos}.")
        return None
    return [genetico[n] for n in nomes]


@st.cache_data
def probabilidades_do_teste(modelo):
    dados, modelos = recursos()
    pipeline, limiar = modelos[modelo]["otimizado"]
    return pipeline.predict_proba(dados.x_test)[:, 1], dados.y_test.to_numpy(), limiar


def tabela(linhas):
    st.dataframe(pd.DataFrame(linhas), use_container_width=True, hide_index=True)


# --- Visão geral ---


def aviso_de_cautela(modelo, genetico):
    dados = disponiveis(genetico, "validacao_aninhada.json")
    if dados is None:
        return
    antes, depois = (dados[0][NO_GENETICO[modelo]][versao] for versao in ("original", "otimizado"))

    def mudanca(metrica):
        inicio, fim = porcentagem(antes[metrica]), porcentagem(depois[metrica])
        return f"continua em {fim}" if inicio == fim else f"vai de {inicio} para {fim}"

    st.warning(
        "**Leia com cautela:** o teste tem só 42 casos malignos. Na validação cruzada aninhada, mais confiável "
        f"por usar os 569 registros, o recall {mudanca('recall')}, e a acurácia {mudanca('accuracy')}."
    )


def matriz(coluna, titulo, valores):
    """Tabela HTML: acertos em azul, erros em laranja, sempre com o nome escrito."""
    def celula(nome, valor, certo):
        cor = "57,135,229" if certo else "217,89,38"
        return (
            f'<td style="width:50%;padding:12px;text-align:center;border:2px solid transparent;'
            f'background-clip:padding-box;background-color:rgba({cor},.18)">'
            f'<div style="font-size:1.8rem;font-weight:600;line-height:1.2">{valor}</div>'
            f'<div style="font-size:.85rem">{nome}</div></td>'
        )

    linhas = (
        celula("Malignos detectados", valores["vp"], True) + celula("Malignos não detectados", valores["fn"], False),
        celula("Alarmes falsos", valores["fp"], False) + celula("Benignos corretos", valores["vn"], True),
    )
    coluna.markdown(f"**{titulo}**")
    coluna.markdown(
        f'<table aria-label="{titulo}" style="width:100%;table-layout:fixed">'
        + "".join(f"<tr>{linha}</tr>" for linha in linhas) + "</table>",
        unsafe_allow_html=True,
    )


def simulador(modelo):
    probabilidades, reais, escolhido = probabilidades_do_teste(modelo)
    st.subheader("E se o limiar fosse outro?")
    st.caption(
        "O limiar é a probabilidade a partir da qual o caso é maligno. Mova o controle para ver o efeito no "
        "modelo otimizado."
    )
    chave, inicial = f"limiar_{modelo}", round(100 * escolhido)
    st.session_state.setdefault(chave, inicial)
    controle, botao = st.columns([3, 1], vertical_alignment="bottom")
    simulado = controle.select_slider(
        "Limiar simulado", range(5, 96), format_func=lambda v: numero(v / 100, 2), key=chave
    ) / 100
    botao.button(
        f"Voltar a {numero(escolhido, 2)}", key="voltar_limiar", use_container_width=True,
        on_click=st.session_state.update, args=({chave: inicial},),
    )
    nao_detectados, alarmes = contar_erros(probabilidades, reais, simulado)
    esquerda, direita = st.columns(2)
    esquerda.metric("Malignos não detectados com este limiar", f"{nao_detectados} de {int(reais.sum())}")
    direita.metric("Alarmes falsos com este limiar", f"{alarmes} de {int((reais == 0).sum())}")
    curva = curva_do_limiar(probabilidades, reais)
    st.altair_chart(graficos.erros_por_limiar(curva, escolhido, simulado), use_container_width=True)
    st.caption("A linha roxa é o limiar simulado.")
    st.warning(
        "**Só demonstração.** O algoritmo escolheu o limiar com os dados de desenvolvimento, sem ver estes pacientes. "
        "Escolher outro olhando para este gráfico seria vazamento de dados, mesmo que ele pareça melhor aqui."
    )
    with st.expander("Ver os números do gráfico"):
        tabela([
            {"Limiar": numero(l["limiar"], 2), "Malignos não detectados": int(l["nao_detectados"]),
             "Alarmes falsos": int(l["alarmes_falsos"])}
            for l in curva.to_dict("records")
        ])


def visao_geral(modelo, comparacao, genetico):
    st.subheader(f"{NOMES[modelo]}: o que mudou com a otimização")
    for coluna, indicador in zip(st.columns(4), indicadores(comparacao[modelo])):
        with coluna.container(border=True):
            st.metric(indicador.nome, indicador.atual)
            cor = CORES_DA_SITUACAO[indicador.situacao]
            st.markdown(f":{cor}[**{indicador.situacao}**]  \nOriginal: {indicador.anterior}")
    aviso_de_cautela(modelo, genetico)

    st.subheader("Acertos e erros nos 114 pacientes de teste")
    original, otimizado = st.columns(2)
    matriz(original, "Original", comparacao[modelo]["original_teste"]["matriz_confusao"])
    matriz(otimizado, "Otimizado", comparacao[modelo]["otimizado_teste"]["matriz_confusao"])
    st.caption(
        "Aqui, os dois modelos foram treinados com os mesmos 455 registros, para a comparação ser justa. Em "
        "\"Analisar paciente\", o original é o entregue na Fase 1, com 341, e por isso pode errar em casos diferentes."
    )
    with st.expander("Ver todos os números"):
        tabela([
            {
                "Modelo": NOMES[nome],
                "Versão": versao,
                "Acurácia": porcentagem(m["accuracy"], 2),
                "Precisão": porcentagem(m["precision"], 2),
                "Recall": porcentagem(m["recall"], 2),
                "F1": porcentagem(m["f1"], 2),
                "ROC-AUC": porcentagem(m["roc_auc"], 2),
                "Falsos negativos": m["matriz_confusao"]["fn"],
                "Falsos positivos": m["matriz_confusao"]["fp"],
            }
            for nome in NOMES
            for chave, versao in VERSOES.items()
            for m in [comparacao[nome][chave]]
        ])
    simulador(modelo)


# --- Algoritmo genético ---


def algoritmo_genetico(modelo, comparacao, genetico):
    nome = NO_GENETICO[modelo]
    st.subheader(f"Evolução da fitness: {NOMES[modelo]}")
    dados = disponiveis(genetico, "historico.csv", "melhores.json", "config.json", "resumo.csv")
    if dados is not None:
        historico, melhores, config, resumo = dados
        original = melhores["modelos"][nome]["validacao_cruzada_do_original"]["fitness"]
        st.altair_chart(graficos.evolucao_da_fitness(evolucao(historico, nome), original), use_container_width=True)
        st.caption(
            "A linha é a média das sementes, e a faixa vai da menor à maior. Quem parou antes mantém o último "
            "valor. O eixo não começa em zero, para as diferenças aparecerem."
        )
        tabela([
            {
                "Experimento": e["experimento"],
                "População": config["experimentos"][e["experimento"]]["populacao"],
                "Taxa de mutação": numero(config["experimentos"][e["experimento"]]["taxa_de_mutacao"], 2),
                "Fitness (média)": numero(e["fitness_media"]),
                "Fitness (desvio)": numero(e["fitness_desvio"]),
                "Recall (média)": porcentagem(e["recall_media"], 2),
                "F1 (média)": porcentagem(e["f1_media"], 2),
                "Gerações (média)": numero(e["geracoes_media"], 1),
                "Avaliações (média)": numero(e["avaliacoes_media"], 1),
            }
            for e in resumo[resumo["modelo"] == nome].to_dict("records")
        ])
        st.caption(
            f"Média de {len(config['sementes'])} sementes, em validação cruzada. Limite de {config['geracoes']} "
            f"gerações, com parada após {config['paciencia']} sem melhora."
        )
    st.markdown("**Melhor configuração encontrada**")
    tabela([
        {"Parâmetro": GENES.get(gene, gene), "Valor": "nenhum" if valor is None else str(valor).replace(".", ",")}
        for gene, valor in comparacao[modelo]["melhores_hiperparametros"].items()
    ])

    complementares = GENETICO / "prints" / "3_validacoes_complementares"
    for titulo, arquivo in {
        "Validação cruzada aninhada": "grafico_validacao_aninhada.png",
        "Comparação com busca aleatória": "grafico_busca_aleatoria.png",
    }.items():
        if (complementares / arquivo).exists():
            st.markdown(f"**{titulo}**")
            st.image(str(complementares / arquivo))


# --- Explicações e uso ---


def qualidade_das_explicacoes(avaliacao):
    da_openai = [c for c in avaliacao["cases"] if not c["used_fallback"]]
    media = avaliacao["average_quality_score"] if da_openai else None
    st.metric("Nota das explicações da OpenAI", "Ainda não avaliada" if media is None else f"{numero(media, 1)} de 100")
    if not da_openai:
        st.info(
            "Os textos abaixo são o texto padrão do app, escrito para seguir a rubrica. Por isso, não recebem nota. "
            "Para avaliar a OpenAI, configure a chave no `.env` e rode `python -m src.llm.evaluator`."
        )
    elif len(da_openai) < len(avaliacao["cases"]):
        st.warning(f"A OpenAI respondeu {len(da_openai)} de {len(avaliacao['cases'])} casos. Só eles entram na nota.")
    for caso in avaliacao["cases"]:
        nota = caso["rubric"]
        situacao = "texto padrão, sem nota" if caso["used_fallback"] else f"{numero(nota['total_score'], 0)} de 100"
        with st.expander(f"{caso['case_type']}: {situacao}"):
            if caso["used_fallback"]:
                st.markdown(caso["interpretation"])
                continue
            tabela([{
                "Estrutura": nota["structure_score"],
                "Fidelidade": nota["fidelity_score"],
                "Características citadas": nota["feature_score"],
                "Segurança clínica": nota["safety_score"],
            }])
            st.caption("Cada critério vale até 25 pontos.")
            st.markdown(caso["interpretation"])


def uso_do_app():
    eventos = load_recent_events(limit=5000)
    if not eventos:
        st.info("Nenhum evento registrado ainda. Analise um paciente para começar.")
        return
    uso = resumir_uso(eventos)
    for coluna, (titulo, valor) in zip(st.columns(4), {
        "Previsões": uso["previsoes"],
        "Tempo típico de resposta": uso["tempo_tipico"],
        "Explicações geradas": uso["explicacoes"],
        "Falhas da OpenAI": uso["falhas"],
    }.items()):
        coluna.metric(titulo, valor)
    st.caption("O tempo típico é a mediana das previsões. Os números vêm de `logs/events.jsonl`, neste computador.")

    if uso["classes"]:
        st.markdown("**Previsões por classe**")
        st.altair_chart(graficos.previsoes_por_classe(pd.DataFrame([
            {"Modelo": NOMES.get(modelo, modelo), "Classe": classe, "Previsões": total, "rotulo": str(total)}
            for (modelo, classe), total in uso["classes"].items()
        ])), use_container_width=True)
    if uso["origens"]:
        st.markdown("**Origem das explicações**")
        tabela([{"Origem": origem, "Explicações": total} for origem, total in uso["origens"].most_common()])

    with st.expander("Ver os últimos eventos"):
        tabela([
            {
                "Data (UTC)": e.get("timestamp", "")[:19].replace("T", " "),
                "Tipo": EVENTOS.get(e.get("event_type"), e.get("event_type")),
                "Situação": "Falhou" if e.get("level") == "ERROR" else "Ok",
                "Descrição": e.get("message"),
                "Tempo (ms)": e.get("latency_ms"),
            }
            for e in eventos[:100]
        ])


def mostrar(modelo):
    comparacao, avaliacao, genetico = carregar()
    geral, evolutivo, explicacoes, uso = st.tabs(["Visão geral", "Algoritmo genético", "Explicações", "Uso do app"])
    with geral:
        visao_geral(modelo, comparacao, genetico)
    with evolutivo:
        algoritmo_genetico(modelo, comparacao, genetico)
    with explicacoes:
        qualidade_das_explicacoes(avaliacao)
    with uso:
        uso_do_app()
