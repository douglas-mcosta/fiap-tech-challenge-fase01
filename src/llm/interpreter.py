"""Cliente OpenAI para interpretação de diagnósticos em linguagem natural."""

import os
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

from src.llm.prompts import SYSTEM_PROMPT_CLINICO, build_diagnostic_prompt
from src.monitoring.logger import log_llm_call

load_dotenv()


@dataclass
class InterpretationResponse:
    """Resposta estruturada da camada de interpretabilidade via LLM."""

    content: str
    llm_model: str
    provider: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    used_fallback: bool = False


def extract_top_deviating_features(
    patient_row: pd.Series,
    x_reference: pd.DataFrame,
    y_reference: pd.Series,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Identifica as `top_k` características celulares com maior desvio padronizado (z-score)."""
    means = x_reference.mean()
    stds = x_reference.std().replace(0, 1e-6)
    means_benign = x_reference[y_reference == 0].mean()
    means_malignant = x_reference[y_reference == 1].mean()

    deviations: list[dict[str, Any]] = []
    for col in x_reference.columns:
        val = float(patient_row[col])
        z = float((val - means[col]) / stds[col])
        deviations.append(
            {
                "feature": col,
                "value": val,
                "z_score": z,
                "abs_z": abs(z),
                "mean_benign": float(means_benign[col]),
                "mean_malignant": float(means_malignant[col]),
            }
        )

    deviations.sort(key=lambda item: item["abs_z"], reverse=True)
    return deviations[:top_k]


def _build_local_fallback_explanation(
    prediction_label: str,
    probability_malignant: float,
    threshold: float,
    top_features: list[dict[str, Any]],
) -> str:
    """Explicação determinística de fallback caso OPENAI_API_KEY não esteja configurada."""
    itens = "\n".join(
        f"- **{f['feature']}**: {f['value']:.4f} (z-score {f['z_score']:+.2f}; "
        f"média benigno {f['mean_benign']:.4f} vs. maligno {f['mean_malignant']:.4f})"
        for f in top_features
    )
    return (
        f"### 1. Resumo do Resultado\n"
        f"O modelo otimizado classificou o caso como **{prediction_label}**, com probabilidade estimada "
        f"de malignidade de **{probability_malignant * 100:.2f}%** frente ao limiar otimizado de "
        f"**{threshold * 100:.2f}%**.\n\n"
        f"### 2. Fatores Celulares Mais Relevantes\n"
        f"{itens}\n\n"
        f"### 3. Insights Acionáveis para a Equipe Médica\n"
        f"- Correlacionar os achados morfológicos destacados acima com exames de imagem e histórico clínico.\n"
        f"- Em casos próximos ao limiar ou com classificação maligna, priorizar revisão anatomopatológica.\n\n"
        f"### 4. Limitações e Aviso Clínico\n"
        f"Esta interpretação foi gerada em modo fallback local (sem chave `OPENAI_API_KEY` ativa). "
        f"O sistema é uma ferramenta de apoio e **a decisão diagnóstica final pertence exclusivamente ao médico**."
    )


class ClinicalLLMInterpreter:
    """Camada de interpretabilidade clínica utilizando a API da OpenAI."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key or self.api_key.startswith("sk-sua-chave"):
            return None
        self._client = OpenAI(api_key=self.api_key)
        return self._client

    def interpret(
        self,
        model_name: str,
        prediction_label: str,
        probability_malignant: float,
        threshold: float,
        model_metrics: dict[str, Any],
        top_features: list[dict[str, Any]],
        clinical_notes: str | None = None,
        temperature: float = 0.2,
    ) -> InterpretationResponse:
        """Gera explicação clínica em linguagem natural via OpenAI (com fallback seguro)."""
        user_prompt = build_diagnostic_prompt(
            model_name=model_name,
            prediction_label=prediction_label,
            probability_malignant=probability_malignant,
            threshold=threshold,
            model_metrics=model_metrics,
            top_features=top_features,
            clinical_notes=clinical_notes,
        )

        client = self._get_client()
        start = time.perf_counter()

        if client is None:
            latency_ms = (time.perf_counter() - start) * 1000
            content = _build_local_fallback_explanation(
                prediction_label, probability_malignant, threshold, top_features
            )
            log_llm_call(
                llm_model="fallback-template",
                latency_ms=latency_ms,
                prompt_tokens=0,
                completion_tokens=0,
                success=True,
                error="OPENAI_API_KEY não configurada; utilizado fallback local.",
            )
            return InterpretationResponse(
                content=content,
                llm_model="fallback-template",
                provider="local-fallback",
                latency_ms=round(latency_ms, 2),
                prompt_tokens=0,
                completion_tokens=0,
                used_fallback=True,
            )

        try:
            completion = client.chat.completions.create(
                model=self.model,
                temperature=temperature,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT_CLINICO},
                    {"role": "user", "content": user_prompt},
                ],
            )
            latency_ms = (time.perf_counter() - start) * 1000
            content = completion.choices[0].message.content or ""
            usage = getattr(completion, "usage", None)
            prompt_tokens = getattr(usage, "prompt_tokens", None)
            completion_tokens = getattr(usage, "completion_tokens", None)

            log_llm_call(
                llm_model=self.model,
                latency_ms=latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                success=True,
            )
            return InterpretationResponse(
                content=content,
                llm_model=self.model,
                provider="openai",
                latency_ms=round(latency_ms, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                used_fallback=False,
            )
        except Exception as exc:
            latency_ms = (time.perf_counter() - start) * 1000
            log_llm_call(
                llm_model=self.model,
                latency_ms=latency_ms,
                prompt_tokens=None,
                completion_tokens=None,
                success=False,
                error=str(exc),
            )
            content = _build_local_fallback_explanation(
                prediction_label, probability_malignant, threshold, top_features
            )
            return InterpretationResponse(
                content=content,
                llm_model=f"{self.model} (fallback)",
                provider="local-fallback",
                latency_ms=round(latency_ms, 2),
                used_fallback=True,
            )
