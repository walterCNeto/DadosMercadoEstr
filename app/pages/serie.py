"""Série: até 4 séries sobrepostas, eixo duplo, período, CSV e vintages."""

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402

comum.cabecalho("Série", "Compare até 4 séries, com eixo esquerdo e direito para unidades diferentes.")
raiz = comum.raiz()
cat = {i.id: i for i in comum.catalogo(raiz)}
com_dados = [k for k in cat if not comum.ler_ultima(raiz, k).empty]
if not com_dados:
    st.info("Nenhuma série em data/export.")
    st.stop()

rotulo = lambda k: f"{cat[k].nome} ({k})"  # noqa: E731
padrao = [k for k in ("ipca",) if k in com_dados] or com_dados[:1]
escolhidas = st.multiselect("Séries (até 4)", com_dados, default=padrao, format_func=rotulo,
                            max_selections=4)
if not escolhidas:
    st.info("Escolha ao menos uma série.")
    st.stop()

# ---- eixos
st.write("**Eixo de cada série**")
eixo = {}
cols = st.columns(len(escolhidas))
primeira_unidade = cat[escolhidas[0]].unidade
for col, k in zip(cols, escolhidas):
    padrao_eixo = "Esquerdo" if cat[k].unidade == primeira_unidade else "Direito"
    eixo[k] = col.radio(rotulo(k), ["Esquerdo", "Direito"], key=f"eixo_{k}", horizontal=True,
                        index=["Esquerdo", "Direito"].index(padrao_eixo))

# ---- período
series = {k: comum.ler_ultima(raiz, k) for k in escolhidas}
dmin = min(s.index[0] for s in series.values()).date()
dmax = max(s.index[-1] for s in series.values()).date()
atalho = st.radio("Período", ["1 ano", "5 anos", "10 anos", "Tudo", "Personalizado"], index=1,
                  horizontal=True)
meses = {"1 ano": 12, "5 anos": 60, "10 anos": 120}
if atalho == "Personalizado":
    faixa = st.date_input("De / até", value=(max(dmin, date(dmax.year - 5, dmax.month, 1)), dmax),
                          min_value=dmin, max_value=dmax, format="DD/MM/YYYY")
    inicio, fim = (faixa[0], faixa[1]) if len(faixa) == 2 else (dmin, dmax)
elif atalho == "Tudo":
    inicio, fim = dmin, dmax
else:
    inicio, fim = (pd.Timestamp(dmax) - pd.DateOffset(months=meses[atalho])).date(), dmax
ini, fi = pd.Timestamp(inicio), pd.Timestamp(fim)

# ---- vintages
completas = {k: comum.ler_serie(raiz, k) for k in escolhidas}
revisadas = [k for k, df in completas.items()
             if (df.groupby("date")["vintage_ts"].nunique() > 1).any()]
vintages = False
if revisadas:
    vintages = st.toggle("Mostrar vintages (revisões)", help="Linha pontilhada: primeira versão "
                         "coletada de cada data. Revisões: " + ", ".join(revisadas))

# ---- gráfico: cada eixo segue o formato (e a escala) da primeira série que o usa
fig = go.Figure()
usa_direito = any(v == "Direito" for v in eixo.values())
janela = {k: series[k].loc[ini:fi] for k in escolhidas}
eixos = {}  # lado -> (fator, kwargs do eixo)
for lado in ("Esquerdo", "Direito"):
    ks = [k for k in escolhidas if eixo[k] == lado]
    if ks:
        eixos[lado] = comum.eixo_ind(cat[ks[0]], pd.concat([janela[k] for k in ks]).to_numpy(float))
for n, k in enumerate(escolhidas):
    s = janela[k]
    lado = eixo[k]
    ax = "y2" if lado == "Direito" else "y"
    fator = eixos[lado][0]
    comum.traco(fig, cat[k], s, fator, name=f"{cat[k].nome} [{cat[k].unidade}]", yaxis=ax,
                line=dict(color=comum.CORES[n], dash=comum.TRACOS[n], width=2))
    if vintages and k in revisadas:
        df = completas[k].sort_values(["date", "vintage_ts"]).drop_duplicates("date", keep="first")
        df = df[(df["date"] >= ini) & (df["date"] <= fi)]
        comum.traco(fig, cat[k], pd.Series(df["value"].to_numpy(float), index=df["date"]), fator,
                    name=f"{cat[k].nome} (1ª coleta)", yaxis=ax, opacity=0.7,
                    line=dict(color=comum.CORES[n], width=1, dash="dot"))
comum.layout_plotly(fig, 460)
fig.update_layout(yaxis=eixos["Esquerdo"][1] if "Esquerdo" in eixos else {})
if usa_direito:
    fig.update_layout(yaxis2=dict(overlaying="y", side="right", showgrid=False, **eixos["Direito"][1]))
st.plotly_chart(fig, use_container_width=True)

# ---- tabela de revisões e download
if vintages:
    linhas = []
    for k in revisadas:
        df = completas[k].sort_values(["date", "vintage_ts"])
        g = df.groupby("date")
        resumo = pd.DataFrame({"primeira": g["value"].first(), "última": g["value"].last(),
                               "versões": g["vintage_ts"].nunique()})
        resumo = resumo[(resumo["versões"] > 1) & (resumo.index >= ini) & (resumo.index <= fi)]
        resumo["diferença"] = resumo["última"] - resumo["primeira"]
        resumo.insert(0, "série", k)
        linhas.append(resumo.reset_index())
    rev = pd.concat(linhas).sort_values("date", ascending=False)
    st.write(f"**Revisões no período** ({len(rev)} datas)")
    if rev.empty:
        st.caption("Nenhuma data revisada no período.")
    else:
        mostra = rev.head(50).copy()
        mostra["data"] = [comum.fmt_data(d, cat[k]) for d, k in zip(mostra["date"], mostra["série"])]
        for c in ("primeira", "última"):
            mostra[c] = [comum.fmt_ind(cat[k], v) for k, v in zip(mostra["série"], mostra[c])]
        mostra["diferença"] = [comum.fmt_dif_ind(cat[k], v) for k, v in zip(mostra["série"], mostra["diferença"])]
        mostra = mostra[["série", "data", "primeira", "última", "versões", "diferença"]]
        st.dataframe(mostra, hide_index=True, use_container_width=True)
    longo = pd.concat([completas[k].assign(serie=k) for k in escolhidas])
    longo = longo[(longo["date"] >= ini) & (longo["date"] <= fi)]
    csv = longo[["serie", "date", "value", "vintage_ts"]].to_csv(index=False).encode("utf-8")
    nome_csv, rotulo_csv = "series_vintages.csv", "Baixar CSV (com vintages)"
else:
    largo = pd.DataFrame({k: series[k].loc[ini:fi] for k in escolhidas})
    largo.index.name = "date"
    csv = largo.reset_index().to_csv(index=False).encode("utf-8")
    nome_csv, rotulo_csv = "series.csv", "Baixar CSV"
st.download_button(rotulo_csv, csv, file_name=nome_csv, mime="text/csv")

with st.expander("Sobre as séries escolhidas"):
    for k in escolhidas:
        i = cat[k]
        st.markdown(f"**{i.nome}** (`{k}`) · {i.fonte} · {comum.FREQ_TXT[i.frequencia]} · "
                    f"{i.unidade} · status: {i.status}" + (f"  \n{i.nota}" if i.nota else ""))
