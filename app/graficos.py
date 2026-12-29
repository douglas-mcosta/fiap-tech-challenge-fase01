"""Gráficos do dashboard, em Altair. O traço ou o formato acompanha a cor em todos eles."""

import altair as alt
import pandas as pd

from src.diagnostico.rotulos import numero

AZUL, LARANJA, VIOLETA, CINZA = "#3987e5", "#d95926", "#8577e8", "#888888"
VIRGULA = "replace(datum.label, '.', ',')"


def _legenda(titulo=None, linha=True, colunas=3):
    traco = {"symbolType": "stroke", "symbolOpacity": 1, "symbolStrokeWidth": 3, "symbolSize": 300} if linha else {}
    return alt.Legend(orient="top", title=titulo, columns=colunas, **traco)


def erros_por_limiar(curva, escolhido, simulado):
    """As duas contagens em toda a faixa, com marcas no limiar escolhido, no padrão e no simulado."""
    nomes = {"nao_detectados": "Malignos não detectados", "alarmes_falsos": "Alarmes falsos"}
    dados = curva.rename(columns=nomes).assign(Limiar=[numero(v, 2) for v in curva["limiar"]])
    longos = dados.melt(["limiar", "Limiar"], list(nomes.values()), "Erro", "Pacientes")
    ordem = list(nomes.values())
    x = alt.X("limiar:Q", title="Limiar de decisão", scale=alt.Scale(domain=[0.05, 0.95], nice=False),
              axis=alt.Axis(labelExpr=VIRGULA, tickCount=9))
    linhas = alt.Chart(longos).mark_line(interpolate="step-after", strokeWidth=2.5).encode(
        x=x,
        y=alt.Y("Pacientes:Q", title="Pacientes", axis=alt.Axis(tickMinStep=1)),
        color=alt.Color("Erro:N", scale=alt.Scale(domain=ordem, range=[LARANJA, AZUL]), legend=_legenda(colunas=1)),
        strokeDash=alt.StrokeDash("Erro:N", scale=alt.Scale(domain=ordem, range=[[1, 0], [6, 3]]),
                                 legend=_legenda(colunas=1)),
    )
    # Cada rótulo fica do lado de fora do seu limiar, para não se sobreporem quando são próximos.
    esquerda = escolhido <= 0.5
    marcas = []
    for limiar, texto, a_esquerda in (
        (escolhido, f"escolhido: {numero(escolhido, 2)}", esquerda), (0.5, "padrão: 0,50", not esquerda)
    ):
        base = alt.Chart(pd.DataFrame({"limiar": [limiar], "texto": [texto]})).encode(x="limiar:Q")
        marcas.append(base.mark_rule(color=CINZA, strokeDash=[3, 3], strokeWidth=1.5))
        marcas.append(base.mark_text(
            align="right" if a_esquerda else "left", dx=-6 if a_esquerda else 6, color=CINZA, fontSize=12
        ).encode(text="texto:N", y=alt.value(8)))
    atual = alt.Chart(pd.DataFrame({"limiar": [simulado]})).mark_rule(color=VIOLETA, strokeWidth=3).encode(x="limiar:Q")
    dica = alt.Chart(dados).mark_rule(opacity=0, strokeWidth=8).encode(x="limiar:Q", tooltip=["Limiar", *ordem])
    return alt.layer(linhas, *marcas, atual, dica).properties(height=300)


def evolucao_da_fitness(dados, original):
    ordem = sorted(dados["experimento"].unique())
    escala = alt.Scale(domain=ordem, range=[AZUL, LARANJA, VIOLETA])
    cores = alt.Color("Experimento:N", scale=escala, legend=_legenda("Experimento"))
    tabela = dados.rename(columns={"experimento": "Experimento", "geracao": "Geração"}).assign(
        **{"Média": dados["media"].map(numero), "Menor": dados["minimo"].map(numero), "Maior": dados["maximo"].map(numero)}
    )
    base = alt.Chart(tabela).encode(x=alt.X("Geração:Q", axis=alt.Axis(tickMinStep=1)))
    eixo = alt.Axis(labelExpr=VIRGULA)
    faixa = base.mark_area(opacity=0.12).encode(
        y=alt.Y("minimo:Q", title="Melhor fitness", scale=alt.Scale(zero=False), axis=eixo), y2="maximo:Q", color=cores
    )
    media = base.mark_line(strokeWidth=2.5).encode(
        y="media:Q", color=cores,
        strokeDash=alt.StrokeDash("Experimento:N", scale=alt.Scale(domain=ordem, range=[[1, 0], [7, 3], [2, 2]]),
                                 legend=_legenda("Experimento")),
    )
    pontos = base.mark_circle(size=60).encode(
        y="media:Q", color=cores, tooltip=["Experimento", "Geração", "Média", "Menor", "Maior"]
    )
    referencia = alt.Chart(pd.DataFrame({"y": [original], "texto": [f"modelo original: {numero(original)}"]}))
    regra = referencia.mark_rule(color=CINZA, strokeDash=[3, 3], strokeWidth=1.5).encode(y="y:Q")
    texto = referencia.mark_text(align="right", dy=-8, color=CINZA, fontSize=12).encode(
        x=alt.value("width"), y="y:Q", text="texto:N"
    )
    return alt.layer(faixa, media, pontos, regra, texto).properties(height=340)


def previsoes_por_classe(dados):
    ordem = ["Maligno", "Benigno"]
    altura = alt.Y("Modelo:N", title=None)
    deslocamento = alt.YOffset("Classe:N", sort=ordem)
    x = alt.X("Previsões:Q", axis=alt.Axis(tickMinStep=1))
    base = alt.Chart(dados).encode(y=altura, yOffset=deslocamento, x=x, tooltip=["Modelo", "Classe", "Previsões"])
    barras = base.mark_bar(size=18, cornerRadiusEnd=4).encode(
        color=alt.Color("Classe:N", scale=alt.Scale(domain=ordem, range=[LARANJA, AZUL]), legend=_legenda(linha=False))
    )
    rotulos = base.mark_text(align="left", dx=5, color=CINZA, fontSize=12).encode(text=alt.Text("rotulo:N"))
    return (barras + rotulos).properties(height=130 + 70 * dados["Modelo"].nunique())


def execucao_ao_vivo(dados, original):
    """Melhor fitness e fitness média de uma execução, com a linha do modelo original."""
    nomes = {"melhor": "Melhor", "media": "Média da população"}
    ordem = list(nomes.values())
    longos = dados.rename(columns={**nomes, "geracao": "Geração"}).melt("Geração", ordem, "Série", "fitness")
    longos["Fitness"] = longos["fitness"].map(numero)
    ultima = max(int(dados["geracao"].max()), 5)
    base = alt.Chart(longos).encode(
        x=alt.X("Geração:Q", scale=alt.Scale(domain=[0, ultima]), axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("fitness:Q", title="Fitness", scale=alt.Scale(zero=False), axis=alt.Axis(labelExpr=VIRGULA)),
        color=alt.Color("Série:N", scale=alt.Scale(domain=ordem, range=[AZUL, LARANJA]), legend=_legenda()),
        tooltip=["Série", "Geração", "Fitness"],
    )
    linhas = base.mark_line(strokeWidth=2.5).encode(
        strokeDash=alt.StrokeDash("Série:N", scale=alt.Scale(domain=ordem, range=[[1, 0], [6, 3]]), legend=_legenda())
    )
    referencia = alt.Chart(pd.DataFrame({"y": [original], "texto": [f"modelo original: {numero(original)}"]}))
    regra = referencia.mark_rule(color=CINZA, strokeDash=[3, 3], strokeWidth=1.5).encode(y="y:Q")
    texto = referencia.mark_text(align="right", dy=12, color=CINZA, fontSize=12).encode(
        x=alt.value("width"), y="y:Q", text="texto:N"
    )
    return alt.layer(linhas, base.mark_circle(size=55), regra, texto).properties(height=320)


def populacao(dados, eixo, titulo, original):
    """Cada ponto é uma configuração: quanto mais escuro, melhor. O melhor tem um anel laranja."""
    logaritmico = eixo == "C"
    escala = alt.Scale(type="log", domain=[0.001, 100]) if logaritmico else alt.Scale(domain=[0, 32], nice=False)
    marcas = alt.Axis(labelExpr=VIRGULA, values=[0.001, 0.01, 0.1, 1, 10, 100], format="~g") if logaritmico else alt.Axis()
    dados = dados.assign(Fitness=dados["fitness"].map(numero), Limiar=[numero(v, 2) for v in dados["limiar"]],
                         Valor=[str(v).replace(".", ",") for v in dados[eixo]])
    dados = dados.rename(columns={"copias": "Cópias"})
    base = alt.Chart(dados).encode(
        x=alt.X(f"{eixo}:Q", title=titulo, scale=escala, axis=marcas),
        y=alt.Y("limiar:Q", title="Limiar de decisão", scale=alt.Scale(domain=[0.18, 0.82], nice=False),
                axis=alt.Axis(labelExpr=VIRGULA)),
        tooltip=[alt.Tooltip("Valor", title=titulo), "Limiar", "Fitness", "Cópias"],
    )
    pontos = base.mark_circle(size=130, opacity=0.9, stroke=CINZA, strokeWidth=0.8).encode(
        color=alt.Color(
            "fitness:Q",
            scale=alt.Scale(domain=[original - 0.05, original + 0.02], range=["#cde2fb", "#184f95"], clamp=True),
            legend=alt.Legend(orient="top", title="Fitness", labelExpr=VIRGULA, format=".2f", tickCount=3),
        )
    )
    anel = base.transform_filter("datum.melhor").mark_point(
        size=330, filled=False, color=LARANJA, strokeWidth=3
    )
    return (pontos + anel).properties(height=320)
