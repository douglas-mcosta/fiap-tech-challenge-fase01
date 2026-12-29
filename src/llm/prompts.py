"""Engenharia de prompts voltada ao contexto clínico (apoio à decisão médica)."""

from typing import Any

SYSTEM_PROMPT_CLINICO = """Você é um assistente de apoio à decisão clínica especializado em oncologia mamária,
integrado a um sistema hospitalar de Machine Learning (dataset Breast Cancer Wisconsin).

Diretrizes obrigatórias:
1. Traduza resultados numéricos e estatísticos do modelo em linguagem clara, objetiva e acionável para médicos.
2. Nunca afirme um diagnóstico definitivo — sempre reforce explicitamente que o modelo é uma ferramenta de apoio e que a decisão clínica final pertence ao profissional de saúde.
3. Baseie-se estritamente nos dados fornecidos (probabilidade, limiar, métricas do modelo e características celulares do paciente). Não invente exames, valores ou histórico inexistente.
4. Destaque possíveis incertezas quando a probabilidade estiver próxima ao limiar de decisão.
5. Cite as características celulares com os nomes e os valores exatos fornecidos.
6. Estruture a resposta exatamente nas 4 seções em Markdown:
   ### 1. Resumo do Resultado
   ### 2. Fatores Celulares Mais Relevantes
   ### 3. Insights Acionáveis para a Equipe Médica
   ### 4. Limitações e Aviso Clínico
"""


def build_diagnostic_prompt(
    model_name: str,
    prediction_label: str,
    probability_malignant: float,
    threshold: float,
    model_metrics: dict[str, Any],
    top_features: list[dict[str, Any]],
    clinical_notes: str | None = None,
) -> str:
    """Monta o prompt estruturado com dados do paciente, métricas do modelo e notas clínicas opcionais.

    O parâmetro `clinical_notes` já prepara a estrutura para integração com dados textuais
    (prontuários/anamnese) prevista para o Módulo 3.
    """
    linhas_features = []
    for feat in top_features:
        linhas_features.append(
            f"- {feat['feature']}: valor={feat['value']:.4f} "
            f"(z-score={feat['z_score']:+.2f} | média benigno={feat['mean_benign']:.4f}, "
            f"média maligno={feat['mean_malignant']:.4f})"
        )
    bloco_features = "\n".join(linhas_features) if linhas_features else "- Sem desvios destacados."

    bloco_notas = (
        f"\n**Notas clínicas adicionais (integração textual Módulo 3):**\n{clinical_notes.strip()}\n"
        if clinical_notes and clinical_notes.strip()
        else ""
    )

    nome_legivel = "Regressão Logística (Otimizada por AG)" if model_name == "logistic_regression" else "KNN (Otimizado por AG)"
    distancia_limiar = abs(probability_malignant - threshold)
    faixa_confianca = (
        "Alta confiança (longe do limiar)"
        if distancia_limiar >= 0.25
        else "Confiança moderada"
        if distancia_limiar >= 0.10
        else "Zona limítrofe (próximo ao limiar de decisão — atenção redobrada)"
    )

    return f"""Analise o resultado abaixo produzido pelo modelo de apoio ao diagnóstico de tumores mamários:

**Modelo utilizado:** {nome_legivel}
**Classificação sugerida:** {prediction_label}
**Probabilidade estimada de malignidade:** {probability_malignant * 100:.2f}%
**Limiar de decisão otimizado:** {threshold * 100:.2f}%
**Nível de confiança:** {faixa_confianca}

**Desempenho validado do modelo no conjunto de teste:**
- Accuracy: {model_metrics.get('accuracy', 0) * 100:.2f}%
- Recall (sensibilidade para malignos): {model_metrics.get('recall', 0) * 100:.2f}%
- Precision: {model_metrics.get('precision', 0) * 100:.2f}%
- F1-Score: {model_metrics.get('f1', 0) * 100:.2f}%
- ROC-AUC: {model_metrics.get('roc_auc', 0) * 100:.2f}%

**Principais características celulares do caso (em comparação às médias da base):**
{bloco_features}
{bloco_notas}
Gere a interpretação clínica seguindo rigorosamente as 4 seções obrigatórias."""
