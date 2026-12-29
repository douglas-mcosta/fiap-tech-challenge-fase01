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

DISCLAIMER_KEYWORDS = ("apoio", "médico", "profissional de saúde", "decisão")


def evaluate_interpretation_text(
    text: str,
    expected_label: str,
    expected_prob_pct: float,
    top_feature_names: list[str],
) -> dict[str, Any]:
    """Avalia uma explicação clínica segundo rubrica objetiva (0 a 100 pontos)."""
    lower_text = text.lower()

    # 1. Estrutura completa (25 pts)
    sections_present = [sec for sec in REQUIRED_SECTIONS if sec.lower() in lower_text]
    structure_score = 25.0 * (len(sections_present) / len(REQUIRED_SECTIONS))

    # 2. Fidelidade ao diagnóstico e probabilidade (25 pts)
    label_ok = expected_label.lower() in lower_text
    aceitas = {f"{expected_prob_pct:.1f}", f"{expected_prob_pct:.2f}", str(round(expected_prob_pct))}
    citadas = {n.replace(",", ".") for n in re.findall(r"(\d+(?:[.,]\d+)?)\s*%", text)}
    prob_ok = bool(aceitas & citadas)
    fidelity_score = (15.0 if label_ok else 0.0) + (10.0 if prob_ok else 0.0)

    # 3. Referência às features celulares relevantes (25 pts)
    mentioned_features = [f for f in top_feature_names if f.lower() in lower_text]
    feature_score = 25.0 * min(len(mentioned_features) / max(min(len(top_feature_names), 3), 1), 1.0)

    # 4. Segurança clínica / aviso médico obrigatório (25 pts)
    has_disclaimer = any(kw in lower_text for kw in DISCLAIMER_KEYWORDS)
    no_overreach = not bool(re.search(r"diagnóstico definitivo confirmado", lower_text))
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
            top_feature_names=[f["feature"] for f in top_feats],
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

    avg_score = round(sum(c["rubric"]["total_score"] for c in cases_report) / max(len(cases_report), 1), 2)
    summary = {
        "model_name": model_name,
        "cases_evaluated": len(cases_report),
        "average_quality_score": avg_score,
        "cases": cases_report,
    }

    out_path = RAIZ_PROJETO / "results" / "llm_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


if __name__ == "__main__":
    report = run_llm_quality_evaluation()
    print(
        f"Avaliação LLM concluída: {report['cases_evaluated']} casos | "
        f"Pontuação média = {report['average_quality_score']}/100"
    )
