"""Interface da Fase 2: apoio ao diagnóstico com os modelos original e otimizado.

    streamlit run app/app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

RAIZ = Path(__file__).resolve().parents[1]
for pasta in (RAIZ / "app", RAIZ / "src", RAIZ):
    if str(pasta) not in sys.path:
        sys.path.append(str(pasta))

import analisar
import resultados
import treinar
from src.diagnostico.caso import NOMES

load_dotenv()
st.set_page_config(page_title="Apoio ao diagnóstico de tumores mamários", page_icon="🩺", layout="wide")


def barra_lateral():
    """Devolve (modelo escolhido, chave da OpenAI, modelo da OpenAI)."""
    with st.sidebar:
        modelo = st.selectbox("Modelo de diagnóstico", list(NOMES), format_func=NOMES.get, key="modelo")
        st.divider()
        st.subheader("Explicação em texto")
        chave_do_ambiente = os.getenv("OPENAI_API_KEY", "")
        # O campo começa vazio mesmo com a chave no .env, para nunca exibi-la.
        chave = st.text_input(
            "Chave da OpenAI (opcional)",
            type="password",
            placeholder="Usando a chave do .env" if chave_do_ambiente else "",
            help="Fica só nesta sessão e não é gravada. Sem ela, o app mostra um texto padrão.",
            key="chave_openai",
        )
        modelo_llm = st.selectbox("Modelo da OpenAI", ["gpt-4o-mini", "gpt-4o"], key="modelo_llm")
    return modelo, chave or chave_do_ambiente, modelo_llm


def main():
    modelo, chave, modelo_llm = barra_lateral()
    st.title("Apoio ao diagnóstico de tumores mamários")
    st.info(
        "Ferramenta de apoio, com fins acadêmicos. A decisão final é sempre de um profissional de saúde.",
        icon="⚕️",
    )
    area_paciente, area_tecnica, area_treino = st.tabs(
        ["Analisar paciente", "Resultados técnicos", "Executar o algoritmo"]
    )
    with area_paciente:
        analisar.mostrar(modelo, chave, modelo_llm)
    with area_tecnica:
        resultados.mostrar(modelo)
    with area_treino:
        treinar.mostrar(modelo)


main()
