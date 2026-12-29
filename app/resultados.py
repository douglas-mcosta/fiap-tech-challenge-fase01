"""Tela "Resultados técnicos": algoritmo genético, explicações e monitoramento."""

import json

import pandas as pd
import streamlit as st

from src.baseline.data_loader import RAIZ_PROJETO
from src.diagnostico.caso import NOMES
from src.diagnostico.rotulos import numero, porcentagem
from src.gerar_artefatos import gerar
from src.llm.evaluator import run_llm_quality_evaluation
from src.monitoring.logger import load_recent_events

RESULTADOS = RAIZ_PROJETO / "results"
GENETICO = RAIZ_PROJETO / "experimentos" / "genetico"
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


@st.cache_data(show_spinner="Carregando os resultados...")
def carregar():
    if not (RESULTADOS / "comparison.json").exists():
        gerar()
    if not (RESULTADOS / "llm_evaluation.json").exists():
        run_llm_quality_evaluation()
    ler = lambda caminho: json.loads(caminho.read_text(encoding="utf-8"))
    return (
        ler(RESULTADOS / "comparison.json"),
        ler(RESULTADOS / "llm_evaluation.json"),
        ler(GENETICO / "config.json"),
        pd.read_csv(GENETICO / "resumo.csv"),
    )


def tabela(linhas):
    st.dataframe(pd.DataFrame(linhas), use_container_width=True, hide_index=True)


def algoritmo_genetico(modelo, comparacao, config, resumo):
    st.subheader("Original e otimizado no conjunto de teste")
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
    st.warning(
        "Leia com cautela: o teste tem só 42 casos malignos. Na validação cruzada aninhada, a Regressão "
        "Logística otimizada ficou praticamente igual à original, e o KNN ganhou recall em troca de mais "
        "falsos positivos. A comparação justa é entre as versões treinadas com 455 registros."
    )

    st.subheader(f"Experimentos do algoritmo genético: {NOMES[modelo]}")
    nome_no_experimento = "regressao_logistica" if modelo == "logistic_regression" else modelo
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
        for e in resumo[resumo["modelo"] == nome_no_experimento].to_dict("records")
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
    for titulo, caminho in {
        "Evolução da fitness": GENETICO / "evolucao_da_fitness.png",
        "Validação cruzada aninhada": complementares / "grafico_validacao_aninhada.png",
        "Comparação com busca aleatória": complementares / "grafico_busca_aleatoria.png",
    }.items():
        if caminho.exists():
            st.markdown(f"**{titulo}**")
            st.image(str(caminho))


def qualidade_das_explicacoes(avaliacao):
    st.metric("Nota média", f"{numero(avaliacao['average_quality_score'], 1)} de 100")
    if any(c["used_fallback"] for c in avaliacao["cases"]):
        st.info("Esta avaliação usou o texto padrão, sem a OpenAI. Ela mede o formato, não a qualidade da LLM.")
    for caso in avaliacao["cases"]:
        nota = caso["rubric"]
        with st.expander(f"{caso['case_type']}: {numero(nota['total_score'], 0)} de 100"):
            tabela([{
                "Estrutura": nota["structure_score"],
                "Fidelidade": nota["fidelity_score"],
                "Características citadas": nota["feature_score"],
                "Segurança clínica": nota["safety_score"],
            }])
            st.caption("Cada critério vale até 25 pontos.")
            st.markdown(caso["interpretation"])


def monitoramento():
    eventos = load_recent_events(limit=100)
    if not eventos:
        st.info("Nenhum evento registrado ainda.")
        return
    tipos = [e.get("event_type") for e in eventos]
    st.caption(f"Últimos {len(eventos)} eventos de `logs/events.jsonl`.")
    for coluna, tipo, titulo in zip(st.columns(3), EVENTOS, ("Previsões", "Explicações", "Experimentos")):
        coluna.metric(titulo, tipos.count(tipo))
    tabela([
        {
            "Data (UTC)": e.get("timestamp", "")[:19].replace("T", " "),
            "Tipo": EVENTOS.get(e.get("event_type"), e.get("event_type")),
            "Situação": "Falhou" if e.get("level") == "ERROR" else "Ok",
            "Descrição": e.get("message"),
            "Tempo (ms)": e.get("latency_ms"),
        }
        for e in eventos
    ])


def mostrar(modelo):
    comparacao, avaliacao, config, resumo = carregar()
    genetico, explicacoes, uso = st.tabs(["Algoritmo genético", "Qualidade das explicações", "Monitoramento"])
    with genetico:
        algoritmo_genetico(modelo, comparacao, config, resumo)
    with explicacoes:
        qualidade_das_explicacoes(avaliacao)
    with uso:
        monitoramento()
