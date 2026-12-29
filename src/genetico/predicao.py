"""Previsão com o limiar otimizado e métricas usadas pelo app e pela LLM."""

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def predict_with_threshold(pipeline, x, threshold=0.5):
    """Devolve (previsões binárias, probabilidades de maligno)."""
    probabilidades = pipeline.predict_proba(x)[:, 1]
    return (probabilidades >= threshold).astype(int), probabilidades


def medir_no_teste(pipeline, limiar, x, y):
    previsto, probabilidades = predict_with_threshold(pipeline, x, limiar)
    vn, fp, fn, vp = confusion_matrix(y, previsto, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y, previsto)), 4),
        "precision": round(float(precision_score(y, previsto, zero_division=0)), 4),
        "recall": round(float(recall_score(y, previsto, zero_division=0)), 4),
        "f1": round(float(f1_score(y, previsto, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y, probabilidades)), 4),
        "matriz_confusao": {"vn": int(vn), "fp": int(fp), "fn": int(fn), "vp": int(vp)},
    }
