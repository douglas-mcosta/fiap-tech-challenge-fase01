"""Validação dos dados digitados ou enviados por CSV."""

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.diagnostico.rotulos import rotulo

MAXIMO_NA_MENSAGEM = 5
MAXIMO_DE_LINHAS = 5000


@dataclass
class Validacao:
    dados: pd.DataFrame | None = None  # colunas na ordem do modelo
    reais: list = field(default_factory=list)  # True, False ou None por linha
    erros: list = field(default_factory=list)
    avisos: list = field(default_factory=list)


def _listar(itens):
    itens = [str(i) for i in itens]
    extras = len(itens) - MAXIMO_NA_MENSAGEM
    return ", ".join(itens[:MAXIMO_NA_MENSAGEM]) + (f" e mais {extras}" if extras > 0 else "")


def ler_csv(conteudo):
    """Devolve (tabela, erro). Só um dos dois é preenchido."""
    try:
        tabela = pd.read_csv(io.BytesIO(conteudo), encoding="utf-8-sig")
    except pd.errors.EmptyDataError:
        return None, "O arquivo está vazio."
    except (UnicodeDecodeError, pd.errors.ParserError):
        return None, "Não foi possível ler o arquivo. Envie um CSV em UTF-8, separado por vírgulas."
    if tabela.empty:
        return None, "O arquivo não tem nenhuma linha de dados."
    if len(tabela) > MAXIMO_DE_LINHAS:
        return None, f"O arquivo tem {len(tabela)} linhas. O limite é {MAXIMO_DE_LINHAS}."
    return tabela, None


def validar(tabela, referencia):
    """Confere a tabela contra `referencia`, os dados vistos no desenvolvimento.

    Erros impedem a análise. Valores fora da faixa conhecida só geram aviso.
    """
    resultado = Validacao()
    faltando = [c for c in referencia.columns if c not in tabela.columns]
    if faltando:
        resultado.erros.append(f"Colunas ausentes: {_listar(faltando)}.")
        return resultado

    dados = tabela[list(referencia.columns)].reset_index(drop=True)
    dados = dados.apply(pd.to_numeric, errors="coerce").astype(float)
    for coluna in dados:
        invalidas = np.flatnonzero(~np.isfinite(dados[coluna]))
        negativas = np.flatnonzero(dados[coluna] < 0)
        if len(invalidas):
            resultado.erros.append(f"{rotulo(coluna)}: valor vazio ou inválido na linha {_listar(invalidas + 1)}.")
        elif len(negativas):
            resultado.erros.append(f"{rotulo(coluna)}: valor negativo na linha {_listar(negativas + 1)}.")
        fora = (dados[coluna] < referencia[coluna].min()) | (dados[coluna] > referencia[coluna].max())
        if fora.any():
            resultado.avisos.append(
                f"{rotulo(coluna)}: fora da faixa vista no treino, na linha {_listar(np.flatnonzero(fora) + 1)}."
            )

    resultado.reais = [None] * len(dados)
    if "diagnosis" in tabela.columns:
        rotulos = tabela["diagnosis"].fillna("").astype(str).str.strip().str.upper().tolist()
        desconhecidos = [i + 1 for i, r in enumerate(rotulos) if r not in ("B", "M", "")]
        if desconhecidos:
            resultado.erros.append(f"Coluna diagnosis: use B, M ou vazio. Confira a linha {_listar(desconhecidos)}.")
        resultado.reais = [{"B": False, "M": True}.get(r) for r in rotulos]

    if not resultado.erros:
        resultado.dados = dados
    return resultado
