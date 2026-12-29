"""Tela "Analisar paciente": escolha do paciente, três resultados e explicação."""

import hashlib
import time

import altair as alt
import pandas as pd
import streamlit as st

from src.baseline.data_loader import RAIZ_PROJETO, carregar_splits
from src.diagnostico.caso import agrupar_por_situacao, avaliar, carregar_modelos, classe, resumir
from src.diagnostico.entrada import ler_csv, validar
from src.diagnostico.rotulos import GRUPOS, MEDIDAS, numero, porcentagem, rotulo
from src.gerar_artefatos import gerar
from src.llm.evaluator import evaluate_interpretation_text
from src.llm.interpreter import ClinicalLLMInterpreter, extract_top_deviating_features, traduzir
from src.monitoring.logger import log_inference

FORMAS = ["Caso da base", "Digitar dados", "Enviar CSV"]
QUALQUER = "Qualquer paciente do teste"
# Validadas para daltonismo nos temas claro e escuro; o formato também muda.
SERIES = {
    "Este paciente": ("#8577e8", "diamond"),
    "Média dos benignos": ("#3987e5", "circle"),
    "Média dos malignos": ("#d95926", "square"),
}


@st.cache_resource(show_spinner="Preparando os modelos...")
def recursos():
    pastas = [RAIZ_PROJETO / "models" / "baseline", RAIZ_PROJETO / "models" / "optimized"]
    if any(len(list(p.glob("*.joblib"))) < 2 for p in pastas):
        gerar()
    return carregar_splits(), carregar_modelos()


@st.cache_data
def casos_do_teste(modelo):
    dados, modelos = recursos()
    casos = avaliar(dados.x_test, modelos[modelo], [bool(v) for v in dados.y_test])
    return casos, agrupar_por_situacao(casos)


@st.cache_data
def referencia():
    """Os 455 registros vistos no desenvolvimento, sem o teste."""
    dados, _ = recursos()
    return pd.concat([dados.x_train, dados.x_val])


# --- Escolha do paciente: cada função devolve (linha, diagnóstico real) ou None ---


def escolher_da_base(modelo):
    dados, _ = recursos()
    _, grupos = casos_do_teste(modelo)
    coluna_situacao, coluna_paciente = st.columns([2, 1])
    situacao = coluna_situacao.selectbox("Situação", [*grupos, QUALQUER], key="situacao")
    posicoes = grupos.get(situacao, range(len(dados.x_test)))
    posicao = coluna_paciente.selectbox("Paciente", list(posicoes), format_func="Paciente {}".format, key="paciente")
    return dados.x_test.iloc[[posicao]], bool(dados.y_test.iloc[posicao])


def digitar():
    base = referencia()
    medianas = base.median()
    st.caption("Os campos começam com valores de exemplo: as medianas da base. Troque pelos dados do paciente.")
    with st.form("formulario"):
        valores = {}
        for grupo, aba in zip(GRUPOS, st.tabs(list(GRUPOS.values()))):
            colunas = aba.columns(2)
            for i, medida in enumerate(MEDIDAS):
                nome = f"{medida}_{grupo}"
                valores[nome] = colunas[i % 2].number_input(
                    rotulo(nome), value=float(medianas[nome]), format="%.4f", key=f"campo_{nome}"
                )
        if st.form_submit_button("Analisar", type="primary"):
            st.session_state["digitado"] = valores
    if "digitado" not in st.session_state:
        return None
    validacao = validar(pd.DataFrame([st.session_state["digitado"]]), base)
    mostrar_problemas(validacao)
    return None if validacao.dados is None else (validacao.dados, None)


def enviar_csv(modelo):
    _, modelos = recursos()
    st.caption(
        "Use o formato de `database/data.csv`, com as 30 características. A coluna `diagnosis` (B ou M) é opcional."
    )
    arquivo = st.file_uploader("Arquivo CSV", type="csv", key="arquivo")
    if arquivo is None:
        return None
    tabela, erro = ler_csv(arquivo.getvalue())
    if erro:
        st.error(erro)
        return None
    validacao = validar(tabela, referencia())
    mostrar_problemas(validacao)
    if validacao.dados is None:
        return None

    casos = avaliar(validacao.dados, modelos[modelo], validacao.reais)
    resultado = pd.DataFrame({
        "Linha": range(1, len(casos) + 1),
        "Diagnóstico real": [classe(c.real) for c in casos],
        "Original": [classe(c.original.maligno) for c in casos],
        "Original: prob. de maligno (%)": [round(100 * c.original.probabilidade, 1) for c in casos],
        "Otimizado": [classe(c.otimizado.maligno) for c in casos],
        "Otimizado: prob. de maligno (%)": [round(100 * c.otimizado.probabilidade, 1) for c in casos],
    })
    st.dataframe(resultado, use_container_width=True, hide_index=True)
    st.download_button("Baixar resultados", resultado.to_csv(index=False).encode("utf-8-sig"), "resultados.csv", "text/csv")
    linha = st.selectbox("Ver uma linha em detalhe", list(resultado["Linha"]), format_func="Linha {}".format, key="linha")
    return validacao.dados.iloc[[linha - 1]], validacao.reais[linha - 1]


def em_lista(mensagens, maximo=5):
    linhas = [f"- {m}" for m in mensagens[:maximo]]
    if len(mensagens) > maximo:
        linhas.append(f"- e mais {len(mensagens) - maximo}.")
    return "\n".join(linhas)


def mostrar_problemas(validacao):
    if validacao.erros:
        st.error("Corrija os dados para analisar:\n\n" + em_lista(validacao.erros))
    elif validacao.avisos:
        st.warning(
            "A previsão é menos confiável com valores fora do que os modelos já viram:\n\n"
            + em_lista(validacao.avisos)
        )


# --- Resultado ---


def barra_do_limiar(resultado):
    cor = "#d95926" if resultado.maligno else "#3987e5"
    descricao = (
        f"Probabilidade de maligno {porcentagem(resultado.probabilidade)}, limiar {porcentagem(resultado.limiar, 0)}"
    )
    return (
        f'<div role="img" aria-label="{descricao}" style="position:relative;height:10px;margin:10px 0 6px;'
        f'border-radius:4px;background:rgba(128,128,128,.25)">'
        f'<div style="width:{100 * resultado.probabilidade:.1f}%;height:100%;border-radius:4px;background:{cor}"></div>'
        f'<div style="position:absolute;left:{100 * resultado.limiar:.1f}%;top:-5px;width:2px;height:20px;'
        f'background:currentColor"></div></div>'
    )


def cartao(coluna, titulo, resultado):
    with coluna.container(border=True):
        st.markdown(f"**{titulo}**")
        st.markdown(f"### {'🟠' if resultado.maligno else '🔵'} {classe(resultado.maligno)}")
        st.markdown(barra_do_limiar(resultado), unsafe_allow_html=True)
        st.markdown(
            f"**{porcentagem(resultado.probabilidade)}** de probabilidade de maligno  \n"
            f"Limiar: {porcentagem(resultado.limiar, 0)}. A partir dele, o caso é maligno."
        )
        if resultado.acertou is not None:
            st.markdown("✅ Acertou" if resultado.acertou else "❌ Errou")


def tres_resultados(caso):
    st.subheader(resumir(caso))
    real, original, otimizado = st.columns(3)
    with real.container(border=True):
        st.markdown("**Diagnóstico real**")
        icone = "⚪" if caso.real is None else "🟠" if caso.real else "🔵"
        st.markdown(f"### {icone} {classe(caso.real)}")
        st.caption("Sem diagnóstico conhecido para comparar." if caso.real is None else "Confirmado na base de dados.")
    cartao(original, "Original (Fase 1)", caso.original)
    cartao(otimizado, "Otimizado (algoritmo genético)", caso.otimizado)
    st.caption(
        "O traço na barra marca o limiar. O original foi treinado com 341 registros, como na Fase 1; o otimizado, com 455."
    )


def grafico_de_fatores(fatores):
    """Posição do paciente e das médias, em desvios-padrão, para caber tudo na mesma escala."""
    dados, _ = recursos()
    medias, desvios = dados.x_train.mean(), dados.x_train.std()
    linhas = []
    for fator in fatores:
        nome = fator["feature"]
        valores = (fator["value"], fator["mean_benign"], fator["mean_malignant"])
        for serie, valor in zip(SERIES, valores):
            linhas.append({
                "Característica": rotulo(nome),
                "Série": serie,
                "Desvios": (valor - medias[nome]) / desvios[nome],
                "Valor": numero(valor),
                "Distância da média": f"{numero((valor - medias[nome]) / desvios[nome], 1)} desvios-padrão",
            })
    tabela = pd.DataFrame(linhas)
    escala = {"domain": list(SERIES)}
    grafico = (
        alt.Chart(tabela)
        .mark_point(filled=True, size=130, opacity=1)
        .encode(
            x=alt.X("Desvios:Q", title="Desvios-padrão (0 = média)",
                    axis=alt.Axis(tickCount=6, labelExpr="replace(datum.label, '.', ',')")),
            y=alt.Y("Característica:N", sort=[rotulo(f["feature"]) for f in fatores], title=None,
                    axis=alt.Axis(labelLimit=220, grid=True)),
            color=alt.Color("Série:N", scale=alt.Scale(**escala, range=[c for c, _ in SERIES.values()]),
                            legend=alt.Legend(orient="top", title=None, columns=1)),
            shape=alt.Shape("Série:N", scale=alt.Scale(**escala, range=[f for _, f in SERIES.values()])),
            tooltip=["Característica", "Série", "Valor", "Distância da média"],
        )
        .properties(height=310)
    )
    st.altair_chart(grafico, use_container_width=True)
    with st.expander("Ver os números"):
        st.dataframe(
            tabela.pivot(index="Característica", columns="Série", values="Valor")[list(SERIES)],
            use_container_width=True,
        )


def explicacao(modelo, caso, fatores, chave_do_caso, chave_openai, modelo_llm):
    st.subheader("Explicação")
    # A chave do campo muda com o paciente: a nota de um nunca vai junto com a de outro.
    notas = st.text_area(
        "Notas clínicas (opcional)",
        placeholder="Ex.: nódulo palpável há 3 meses, histórico familiar positivo.",
        help="Entram na explicação, mas não mudam a previsão dos modelos.",
        key=f"notas_{chave_do_caso}",
    )
    st.caption("As notas são enviadas à OpenAI. Não inclua nome, documento ou outro dado que identifique o paciente.")

    if st.button("Explicar resultado", type="primary", key="explicar"):
        _, modelos = recursos()
        resultado = caso.otimizado
        nomeados = traduzir(fatores)
        with st.spinner("Preparando a explicação..."):
            resposta = ClinicalLLMInterpreter(api_key=chave_openai, model=modelo_llm).interpret(
                model_name=modelo,
                prediction_label=classe(resultado.maligno),
                probability_malignant=resultado.probabilidade,
                threshold=resultado.limiar,
                model_metrics=modelos[modelo]["metricas"],
                top_features=nomeados,
                clinical_notes=notas,
            )
        nota = evaluate_interpretation_text(
            resposta.content, classe(resultado.maligno), 100 * resultado.probabilidade, nomeados
        )
        st.session_state["explicacao"] = (chave_do_caso, resposta, nota, bool(chave_openai))

    chave_salva, resposta, nota, tinha_chave = st.session_state.get("explicacao", (None,) * 4)
    if chave_salva != chave_do_caso:
        return
    if not resposta.used_fallback:
        st.success(f"Fonte: OpenAI ({resposta.llm_model}), em {numero(resposta.latency_ms / 1000, 1)} s.")
    elif tinha_chave:
        st.warning("Fonte: texto padrão. A OpenAI não respondeu; confira a chave e a conexão.")
    else:
        st.info("Fonte: texto padrão. Para usar a OpenAI, informe a chave no menu lateral.")
    with st.container(border=True):
        st.markdown(resposta.content)
    if not resposta.used_fallback:  # o texto padrão foi escrito para seguir a rubrica
        st.caption(f"Nota automática da explicação: {numero(nota['total_score'], 0)} de 100.")


def registrar_uma_vez(modelo, caso, chave_do_caso, milissegundos):
    """O Streamlit reexecuta a tela a cada clique; o log só recebe previsões novas."""
    if st.session_state.get("ultima_previsao") == chave_do_caso:
        return
    st.session_state["ultima_previsao"] = chave_do_caso
    log_inference(f"{modelo}_optimized", int(caso.otimizado.maligno), caso.otimizado.probabilidade, milissegundos)


def mostrar(modelo, chave_openai, modelo_llm):
    dados, modelos = recursos()
    forma = st.radio("Paciente", FORMAS, horizontal=True, key="forma")
    if forma == FORMAS[0]:
        paciente = escolher_da_base(modelo)
    elif forma == FORMAS[1]:
        paciente = digitar()
    else:
        paciente = enviar_csv(modelo)
    if paciente is None:
        return

    linha, real = paciente
    inicio = time.perf_counter()
    caso = avaliar(linha, modelos[modelo], [real])[0]
    milissegundos = 1000 * (time.perf_counter() - inicio)
    identidade = f"{modelo}|{forma}|{linha.index[0]}|{linha.iloc[0].tolist()}"
    chave_do_caso = hashlib.sha256(identidade.encode()).hexdigest()[:16]
    registrar_uma_vez(modelo, caso, chave_do_caso, milissegundos)

    tres_resultados(caso)
    st.subheader("O que mais chama a atenção neste paciente")
    fatores = extract_top_deviating_features(linha.iloc[0], dados.x_train, dados.y_train, top_k=5)
    st.caption(
        "As cinco características mais distantes da média da base. Elas descrevem o paciente; não são a causa da previsão."
    )
    grafico_de_fatores(fatores)
    explicacao(modelo, caso, fatores, chave_do_caso, chave_openai, modelo_llm)
