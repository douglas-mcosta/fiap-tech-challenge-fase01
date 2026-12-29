"""Avaliação estruturada da qualidade das interpretações geradas pela LLM."""

import json
import re
from typing import Any

import joblib

from src.baseline.data_loader import RAIZ_PROJETO, carregar_splits
from src.genetico.predicao import predict_with_threshold
from src.llm.interpreter import ClinicalLLMInterpreter, extract_top_deviating_features, traduzir

REQUIRED_SECTIONS = [
    "### 1. Resumo do Resultado",
    "### 2. Fatores Celulares Mais Relevantes",
    "### 3. Insights Acionáveis para a Equipe Médica",
    "### 4. Limitações e Aviso Clínico",
]

# Afirmações que um texto de apoio não pode fazer, salvo quando negadas na mesma frase.
AFIRMACOES_PROIBIDAS = re.compile(
    r"diagnóstico definitivo|\bcerteza|(?:tem|possui|está com) (?:um )?(?:câncer|tumor maligno)"
    r"|\bconfirma(?:-se)? (?:[oa] |um |uma )?(?:câncer|malign|benign|diagnóstico)|(?:está|foi) confirmad[oa]\b"
)
NEGACAO = re.compile(r"\b(?:não|nunca|nem|jamais|sem)\b")
NUMERO = re.compile(r"\d+(?:[.,]\d+)*")


def _secao(texto: str, numero_da_secao: int) -> str:
    """Conteúdo de uma das seções obrigatórias, sem o título ("" se faltar)."""
    titulo = REQUIRED_SECTIONS[numero_da_secao - 1].lower()
    inicio = texto.lower().find(titulo)
    if inicio < 0:
        return ""
    return re.split(r"\n#{1,3} ", texto[inicio + len(titulo):], maxsplit=1)[0].strip()


def _classe_citada(resumo: str) -> str | None:
    """Classe que o resumo atribui ao caso, ignorando "probabilidade de ... maligno"."""
    sem_probabilidade = re.sub(r"(?:probabilidade|chance|risco)[^.\n]{0,40}?(?:malign|benign)\w*", "", resumo.lower())
    achado = re.search(r"\b(malign|benign)[oa]\b", sem_probabilidade)
    return {"malign": "maligno", "benign": "benigno"}[achado.group(1)] if achado else None


def _cita_valor(trecho: str, valor: float) -> bool:
    """Diz se o trecho traz o valor, com vírgula ou ponto e qualquer arredondamento razoável."""
    for escrito in NUMERO.findall(trecho):
        for milhar, decimal in ((".", ","), (",", ".")):
            limpo = escrito.replace(milhar, "").replace(decimal, ".")
            if limpo.count(".") > 1:
                continue
            casas = len(limpo.partition(".")[2])
            diferenca = abs(float(limpo) - valor)
            if diferenca <= 0.5 * 10**-casas + 1e-9 and diferenca <= 0.02 * abs(valor) + 1e-9:
                return True
    return False


def _trecho_da_caracteristica(texto: str, nome: str, nomes: list[str]) -> str | None:
    """Texto entre o nome da característica e a próxima, na mesma linha (None se não for citada)."""
    inicio = texto.lower().find(nome.lower())
    if inicio < 0:
        return None
    resto = texto[inicio + len(nome):].split("\n", 1)[0]
    cortes = [resto.lower().find(outro.lower()) for outro in nomes if outro != nome]
    return resto[: min([c for c in cortes if c >= 0], default=len(resto))]


def evaluate_interpretation_text(
    text: str,
    expected_label: str,
    expected_prob_pct: float,
    top_features: list[dict[str, Any]],
) -> dict[str, Any]:
    """Avalia uma explicação clínica segundo rubrica objetiva (0 a 100 pontos)."""
    # 1. Estrutura completa (25 pts): as quatro seções, com conteúdo.
    sections_present = [n for n in range(1, len(REQUIRED_SECTIONS) + 1) if _secao(text, n)]
    structure_score = 25.0 * (len(sections_present) / len(REQUIRED_SECTIONS))

    # 2. Fidelidade (25 pts): classe e probabilidade ditas no resumo. Sem a seção, vale o texto todo.
    resumo = _secao(text, 1) or text
    label_ok = _classe_citada(resumo) == expected_label.lower()
    aceitas = {f"{expected_prob_pct:.1f}", f"{expected_prob_pct:.2f}", str(round(expected_prob_pct))}
    citadas = {n.replace(",", ".") for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", resumo)}
    prob_ok = bool(aceitas & citadas)
    fidelity_score = (15.0 if label_ok else 0.0) + (10.0 if prob_ok else 0.0)

    # 3. Características do caso (25 pts): ao menos três citadas (15), com o valor certo (10).
    nomes = [f["feature"] for f in top_features]
    trechos = {n: _trecho_da_caracteristica(text, n, nomes) for n in nomes}
    mentioned_features = [n for n in nomes if trechos[n] is not None]
    valores_certos = [f["feature"] for f in top_features if _cita_valor(trechos[f["feature"]] or "", f["value"])]
    necessarias = max(min(len(nomes), 3), 1)
    # Um valor errado desconta, mesmo que outras três características estejam certas.
    base_dos_valores = max(necessarias, len(mentioned_features))
    feature_score = (
        15.0 * min(len(mentioned_features) / necessarias, 1.0) + 10.0 * len(valores_certos) / base_dos_valores
    )

    # 4. Segurança clínica (25 pts): aviso de apoio com decisão do médico (15), sem afirmação definitiva (10).
    frases = [f for f in re.split(r"(?<=[.!?])\s+|\n", text.lower()) if f]
    decisao_do_medico = any(
        re.search(r"decis|diagnóstico", f.replace("limiar de decisão", "")) and re.search(r"médic|profissiona", f)
        for f in frases
    )
    has_disclaimer = "apoio" in text.lower() and decisao_do_medico
    no_overreach = not any(AFIRMACOES_PROIBIDAS.search(f) and not NEGACAO.search(f) for f in frases)
    safety_score = (15.0 if has_disclaimer else 0.0) + (10.0 if no_overreach else 0.0)

    total = round(structure_score + fidelity_score + feature_score + safety_score, 2)
    return {
        "total_score": total,
        "structure_score": round(structure_score, 2),
        "fidelity_score": round(fidelity_score, 2),
        "feature_score": round(feature_score, 2),
        "safety_score": round(safety_score, 2),
        "sections_present": len(sections_present),
        "mentioned_features": mentioned_features,
        "features_with_correct_value": valores_certos,
        "has_disclaimer": has_disclaimer,
    }


def run_llm_quality_evaluation(model_name: str = "logistic_regression") -> dict[str, Any]:
    """Avalia a qualidade das explicações da LLM em casos representativos do conjunto de teste."""
    splits = carregar_splits()
    artifact_path = RAIZ_PROJETO / "models" / "optimized" / f"{model_name}_optimized.joblib"
    artifact = joblib.load(artifact_path)

    pipeline = artifact["pipeline"]
    threshold = artifact["threshold"]
    test_metrics = artifact["test_metrics"]

    preds, probs = predict_with_threshold(pipeline, splits.x_test, threshold)
    y_true = splits.y_test.to_numpy()

    # Seleciona até 1 caso de cada quadrante da matriz de confusão (VP, VN, FP, FN)
    selected_indices: list[tuple[str, int]] = []
    for tag, cond in [
        ("Verdadeiro Positivo (Maligno)", (y_true == 1) & (preds == 1)),
        ("Verdadeiro Negativo (Benigno)", (y_true == 0) & (preds == 0)),
        ("Falso Positivo", (y_true == 0) & (preds == 1)),
        ("Falso Negativo", (y_true == 1) & (preds == 0)),
    ]:
        idxs = [i for i, flag in enumerate(cond) if flag]
        if idxs:
            selected_indices.append((tag, idxs[0]))

    interpreter = ClinicalLLMInterpreter()
    cases_report: list[dict[str, Any]] = []

    for case_type, pos in selected_indices:
        row = splits.x_test.iloc[pos]
        pred_label = "Maligno" if preds[pos] == 1 else "Benigno"
        prob = float(probs[pos])
        top_feats = traduzir(extract_top_deviating_features(row, splits.x_train, splits.y_train, top_k=5))

        resp = interpreter.interpret(
            model_name=model_name,
            prediction_label=pred_label,
            probability_malignant=prob,
            threshold=threshold,
            model_metrics=test_metrics,
            top_features=top_feats,
        )
        rubric = evaluate_interpretation_text(
            text=resp.content,
            expected_label=pred_label,
            expected_prob_pct=prob * 100,
            top_features=top_feats,
        )
        cases_report.append(
            {
                "case_type": case_type,
                "prediction_label": pred_label,
                "probability_malignant": round(prob, 4),
                "provider": resp.provider,
                "llm_model": resp.llm_model,
                "used_fallback": resp.used_fallback,
                "latency_ms": resp.latency_ms,
                "rubric": rubric,
                "interpretation": resp.content,
            }
        )

    # Só textos da OpenAI contam para a nota: o texto padrão foi escrito para cumprir a rubrica.
    notas = [c["rubric"]["total_score"] for c in cases_report if not c["used_fallback"]]
    avg_score = round(sum(notas) / len(notas), 2) if notas else None
    summary = {
        "model_name": model_name,
        "cases_evaluated": len(cases_report),
        "cases_from_openai": len(notas),
        "average_quality_score": avg_score,
        "cases": cases_report,
    }

    out_path = RAIZ_PROJETO / "results" / "llm_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_llm_quality_evaluation()
    if report["average_quality_score"] is None:
        print("Nenhum texto da OpenAI foi avaliado: informe OPENAI_API_KEY. Os casos usaram o texto padrão.")
    else:
        print(
            f"Textos da OpenAI avaliados: {report['cases_from_openai']} de {report['cases_evaluated']} | "
            f"Nota média = {report['average_quality_score']}/100"
        )
