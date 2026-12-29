"""Interface Streamlit — Tech Challenge Fase 2 (Otimização de Modelos de Diagnóstico + OpenAI)."""

import json
import os
import sys
import time
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

for pasta in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(pasta) not in sys.path:
        sys.path.append(str(pasta))

from src.baseline.data_loader import RAIZ_PROJETO, carregar_splits
from src.genetico.predicao import predict_with_threshold
from src.gerar_artefatos import gerar
from src.llm.evaluator import evaluate_interpretation_text, run_llm_quality_evaluation
from src.llm.interpreter import ClinicalLLMInterpreter, extract_top_deviating_features
from src.monitoring.logger import load_recent_events, log_inference

load_dotenv()

st.set_page_config(
    page_title="Tech Challenge Fase 2 — Diagnóstico + AG + LLM",
    page_icon="🩺",
    layout="wide",
)

RESULTS_DIR = RAIZ_PROJETO / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
MODELS_DIR = RAIZ_PROJETO / "models"
GA_DIR = RAIZ_PROJETO / "experimentos" / "genetico"


@st.cache_resource
def carregar_recursos():
    """Carrega splits, modelos baseline/otimizados e resultados dos experimentos."""
    if not (RESULTS_DIR / "comparison.json").exists():
        gerar()
    if not (RESULTS_DIR / "llm_evaluation.json").exists():
        run_llm_quality_evaluation("logistic_regression")

    splits = carregar_splits()
    comparison = json.loads((RESULTS_DIR / "comparison.json").read_text(encoding="utf-8"))
    experiments = pd.read_csv(GA_DIR / "resumo.csv")
    ga_config = json.loads((GA_DIR / "config.json").read_text(encoding="utf-8"))
    llm_eval = json.loads((RESULTS_DIR / "llm_evaluation.json").read_text(encoding="utf-8"))

    baseline_models = {
        "logistic_regression": joblib.load(MODELS_DIR / "baseline" / "logistic_regression.joblib"),
        "knn": joblib.load(MODELS_DIR / "baseline" / "knn.joblib"),
    }
    optimized_artifacts = {
        "logistic_regression": joblib.load(MODELS_DIR / "optimized" / "logistic_regression_optimized.joblib"),
        "knn": joblib.load(MODELS_DIR / "optimized" / "knn_optimized.joblib"),
    }
    return splits, comparison, experiments, ga_config, llm_eval, baseline_models, optimized_artifacts


def main():
    splits, comparison, experiments, ga_config, llm_eval, baseline_models, optimized_artifacts = carregar_recursos()

    st.title("🩺 Tech Challenge Fase 2 — Otimização de Modelos de Diagnóstico")
    st.caption(
        "Algoritmos Genéticos aplicados aos modelos da Fase 1 (Regressão Logística e KNN — "
        "Breast Cancer Wisconsin) + Interpretabilidade Clínica com OpenAI."
    )

    with st.sidebar:
        st.header("Configurações")
        model_choice = st.selectbox(
            "Modelo de Diagnóstico",
            options=["logistic_regression", "knn"],
            format_func=lambda m: "Regressão Logística" if m == "logistic_regression" else "KNN",
        )
        openai_key_input = st.text_input(
            "OPENAI_API_KEY (opcional se já estiver no .env)",
            value=os.getenv("OPENAI_API_KEY", ""),
            type="password",
            help="Informe sua chave da OpenAI para gerar explicações em tempo real via GPT-4o-mini.",
        )
        openai_model = st.selectbox(
            "Modelo OpenAI",
            options=["gpt-4o-mini", "gpt-4o"],
            index=0,
        )
        st.divider()
        st.info(
            "Ferramenta de **apoio à decisão clínica**. A responsabilidade pelo diagnóstico "
            "final permanece exclusivamente com o profissional de saúde."
        )

    tab_diag, tab_ga, tab_llm_eval, tab_mon = st.tabs(
        [
            "🔍 Diagnóstico & LLM",
            "🧬 Algoritmo Genético (3 Experimentos)",
            "📝 Qualidade das Interpretações",
            "📊 Monitoramento & Logs",
        ]
    )

    # --- ABA 1: DIAGNÓSTICO & LLM ---
    with tab_diag:
        st.subheader("Análise de Caso do Conjunto de Teste (Original vs. Otimizado)")
        n_test = len(splits.x_test)
        case_idx = st.slider("Selecione o índice do paciente (conjunto de teste)", 0, n_test - 1, 0)

        patient_row = splits.x_test.iloc[case_idx]
        patient_df = splits.x_test.iloc[[case_idx]]
        real_label = "Maligno" if int(splits.y_test.iloc[case_idx]) == 1 else "Benigno"

        clinical_notes = st.text_area(
            "Notas clínicas adicionais (opcional — preparação para integração textual do Módulo 3)",
            placeholder="Ex.: Paciente relata nódulo palpável há 3 meses, histórico familiar positivo...",
            height=80,
        )

        # Inferência Baseline vs Otimizado
        base_model = baseline_models[model_choice]
        opt_art = optimized_artifacts[model_choice]
        opt_model = opt_art["pipeline"]
        opt_threshold = opt_art["threshold"]

        t0 = time.perf_counter()
        base_prob = float(base_model.predict_proba(patient_df)[:, 1][0])
        base_pred = int(base_prob >= 0.5)
        t1 = time.perf_counter()
        opt_preds, opt_probs = predict_with_threshold(opt_model, patient_df, opt_threshold)
        opt_pred = int(opt_preds[0])
        opt_prob = float(opt_probs[0])
        opt_latency_ms = (time.perf_counter() - t1) * 1000

        log_inference(
            model_name=f"{model_choice}_optimized",
            prediction=opt_pred,
            probability_malignant=opt_prob,
            latency_ms=opt_latency_ms,
        )

        c1, c2, c3 = st.columns(3)
        c1.metric("Diagnóstico Real (Base)", real_label)
        c2.metric(
            "Original (Fase 1)",
            "Maligno" if base_pred == 1 else "Benigno",
            f"Prob. Maligno: {base_prob * 100:.2f}% (limiar 50%)",
        )
        c3.metric(
            "Otimizado (AG Fase 2)",
            "Maligno" if opt_pred == 1 else "Benigno",
            f"Prob. Maligno: {opt_prob * 100:.2f}% (limiar {opt_threshold * 100:.1f}%)",
        )

        top_feats = extract_top_deviating_features(patient_row, splits.x_train, splits.y_train, top_k=5)
        with st.expander("Ver Top 5 características celulares mais discrepantes do caso"):
            st.dataframe(pd.DataFrame(top_feats).drop(columns=["abs_z"]), use_container_width=True)

        if st.button("✨ Gerar Interpretação Clínica com OpenAI", type="primary"):
            with st.spinner("Consultando LLM para interpretação clínica..."):
                interpreter = ClinicalLLMInterpreter(api_key=openai_key_input, model=openai_model)
                pred_label = "Maligno" if opt_pred == 1 else "Benigno"
                resp = interpreter.interpret(
                    model_name=model_choice,
                    prediction_label=pred_label,
                    probability_malignant=opt_prob,
                    threshold=opt_threshold,
                    model_metrics=opt_art["test_metrics"],
                    top_features=top_feats,
                    clinical_notes=clinical_notes,
                )
                rubric = evaluate_interpretation_text(
                    text=resp.content,
                    expected_label=pred_label,
                    expected_prob_pct=opt_prob * 100,
                    top_feature_names=[f["feature"] for f in top_feats],
                )

            if resp.used_fallback:
                st.warning(
                    "Chave `OPENAI_API_KEY` não configurada ou indisponível — exibindo explicação em modo fallback local."
                )
            else:
                st.success(
                    f"Explicação gerada via **{resp.llm_model}** em {resp.latency_ms:.0f} ms "
                    f"(tokens: {resp.prompt_tokens} prompt / {resp.completion_tokens} resposta)."
                )

            st.markdown(resp.content)
            st.caption(
                f"Qualidade automática da interpretação: **{rubric['total_score']}/100** "
                f"(Estrutura: {rubric['structure_score']}/25 | Fidelidade: {rubric['fidelity_score']}/25 | "
                f"Features: {rubric['feature_score']}/25 | Segurança clínica: {rubric['safety_score']}/25)"
            )

    # --- ABA 2: ALGORITMO GENÉTICO ---
    with tab_ga:
        st.subheader("Comparativo no Conjunto de Teste: Original vs. Otimizado")
        rows_comp = []
        for m_key, m_label in [("logistic_regression", "Regressão Logística"), ("knn", "KNN")]:
            comp = comparison[m_key]
            for versao, metricas in [
                ("Entregue na Fase 1 (341 de treino)", comp["fase1_teste"]),
                ("Original (455 de treino)", comp["original_teste"]),
                ("Otimizado (455 de treino)", comp["otimizado_teste"]),
            ]:
                rows_comp.append(
                    {
                        "Modelo": m_label,
                        "Versão": versao,
                        "Accuracy": metricas["accuracy"],
                        "Precision": metricas["precision"],
                        "Recall": metricas["recall"],
                        "F1-Score": metricas["f1"],
                        "ROC-AUC": metricas["roc_auc"],
                        "Falsos Negativos (FN)": metricas["matriz_confusao"]["fn"],
                        "Falsos Positivos (FP)": metricas["matriz_confusao"]["fp"],
                    }
                )
        st.dataframe(pd.DataFrame(rows_comp), use_container_width=True, hide_index=True)
        st.caption(
            "A comparação justa é entre Original e Otimizado, treinados com os mesmos 455 registros. "
            "O teste tem só 42 casos malignos: na validação cruzada aninhada, a Regressão Logística "
            "otimizada ficou praticamente igual à original, e o KNN ganhou recall em troca de mais "
            "falsos positivos."
        )

        comp_plot = PLOTS_DIR / "comparativo_baseline_vs_otimizado.png"
        if comp_plot.exists():
            st.image(str(comp_plot))

        st.subheader("Resultados dos 3 Experimentos do Algoritmo Genético")
        nome_no_ag = "regressao_logistica" if model_choice == "logistic_regression" else model_choice
        do_modelo = experiments[experiments["modelo"] == nome_no_ag]
        exp_rows = [
            {
                "Experimento": linha["experimento"],
                "População": ga_config["experimentos"][linha["experimento"]]["populacao"],
                "Mutação": ga_config["experimentos"][linha["experimento"]]["taxa_de_mutacao"],
                "Fitness (média)": linha["fitness_media"],
                "Fitness (desvio)": linha["fitness_desvio"],
                "Recall (média)": linha["recall_media"],
                "F1 (média)": linha["f1_media"],
                "Gerações (média)": linha["geracoes_media"],
                "Avaliações (média)": linha["avaliacoes_media"],
            }
            for linha in do_modelo.to_dict("records")
        ]
        st.dataframe(pd.DataFrame(exp_rows).round(4), use_container_width=True, hide_index=True)
        st.caption(
            f"Média de {len(ga_config['sementes'])} sementes, em validação cruzada. Limite de "
            f"{ga_config['geracoes']} gerações, com parada após {ga_config['paciencia']} sem melhora."
        )

        for grafico in (
            GA_DIR / "evolucao_da_fitness.png",
            GA_DIR / "prints" / "3_validacoes_complementares" / "grafico_validacao_aninhada.png",
            GA_DIR / "prints" / "3_validacoes_complementares" / "grafico_busca_aleatoria.png",
        ):
            if grafico.exists():
                st.image(str(grafico))

        st.markdown("**Melhores hiperparâmetros encontrados pelo AG:**")
        st.json(comparison[model_choice]["melhores_hiperparametros"])

    # --- ABA 3: QUALIDADE DAS INTERPRETAÇÕES LLM ---
    with tab_llm_eval:
        st.subheader("Avaliação Estruturada das Interpretações Geradas")
        st.metric("Pontuação Média na Rubrica Clínica", f"{llm_eval['average_quality_score']} / 100")
        for case in llm_eval["cases"]:
            with st.expander(
                f"{case['case_type']} — Nota: {case['rubric']['total_score']}/100 "
                f"({case['llm_model']})"
            ):
                st.markdown(case["interpretation"])
                st.json(case["rubric"])

    # --- ABA 4: MONITORAMENTO & LOGS ---
    with tab_mon:
        st.subheader("Monitoramento e Logging Estruturado (events.jsonl)")
        events = load_recent_events(limit=50)
        if not events:
            st.info("Nenhum evento registrado ainda.")
        else:
            df_events = pd.DataFrame(events)
            col1, col2, col3 = st.columns(3)
            col1.metric("Eventos Recentes", len(events))
            inf_events = [e for e in events if e.get("event_type") == "model_inference"]
            llm_events = [e for e in events if e.get("event_type") == "llm_interpretation"]
            col2.metric("Inferências Registradas", len(inf_events))
            col3.metric("Chamadas LLM Registradas", len(llm_events))

            cols_display = [c for c in ["timestamp", "level", "event_type", "message", "latency_ms"] if c in df_events.columns]
            st.dataframe(df_events[cols_display], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
