"""Focus: evolução semanal da mediana das expectativas para cada ano-alvo."""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402

VARIAVEIS = [("ipca", "IPCA (% no ano)"), ("pib", "PIB real (% a.a.)"),
             ("selic", "Selic, fim de ano (% a.a.)"), ("cambio", "Câmbio, fim de ano (R$/US$)")]
HORIZONTES = range(4)
ANOS_PADRAO = (2027, 2028, 2029)

comum.cabecalho("Focus", "Mediana das expectativas do Boletim Focus (BCB) para cada ano-alvo, por data "
                         "da pesquisa. O sufixo _aN do catálogo é o ano-alvo menos o ano da pesquisa.")
raiz = comum.raiz()


def evolucao(prefixo: str, ano: int) -> pd.Series:
    """Mediana para `ano`, de cada pesquisa que a projeta (juntando os horizontes a0..a3)."""
    partes = []
    for n in HORIZONTES:
        s = comum.ler_ultima(raiz, f"{prefixo}_a{n}")
        partes.append(s[s.index.year + n == ano])
    return pd.concat(partes).sort_index() if partes else pd.Series(dtype=float)


mediana = st.radio("Estatística", ["Mediana de todas as instituições", "Mediana Top 5"], horizontal=True)
prefixo = "focus_top5_" if mediana.endswith("Top 5") else "focus_"
todos = {v: {a: evolucao(prefixo + v, a) for a in range(2024, 2032)} for v, _ in VARIAVEIS}
disponiveis = sorted({a for d in todos.values() for a, s in d.items() if not s.empty})
if not disponiveis:
    st.info("Sem dados do Focus em data/export.")
    st.stop()
anos = st.multiselect("Anos-alvo", disponiveis, default=[a for a in ANOS_PADRAO if a in disponiveis])
janela = st.select_slider("Janela", ["6 meses", "12 meses", "24 meses", "Tudo"], value="12 meses")
meses = {"6 meses": 6, "12 meses": 12, "24 meses": 24}

colunas = st.columns(2)
cat = comum.por_id(raiz)
for n, (v, titulo) in enumerate(VARIAVEIS):
    ind = cat[f"{prefixo}{v}_a0"]  # os horizontes a0..a3 compartilham o formato
    fig = go.Figure()
    for j, ano in enumerate(sorted(anos)):
        s = todos[v][ano]
        if s.empty:
            continue
        if janela != "Tudo":
            s = s[s.index > s.index[-1] - pd.DateOffset(months=meses[janela])]
        comum.traco(fig, ind, s, name=str(ano), mode="lines",
                    line=dict(color=comum.CORES[j % 4], dash=comum.TRACOS[j % 4], width=2))
    fig.update_layout(title=dict(text=titulo, font=dict(size=14)))
    comum.layout_plotly(fig, 330)
    fig.update_yaxes(**comum.eixo_ind(ind)[1])
    colunas[n % 2].plotly_chart(fig, use_container_width=True)
    ultimos = [f"{a}: {comum.fmt_ind(ind, todos[v][a].iloc[-1])}" for a in sorted(anos) if not todos[v][a].empty]
    colunas[n % 2].caption("Última pesquisa — " + " · ".join(ultimos) if ultimos else "Sem dados.")
