"""Cenários 2027–2029: tabela ICAAP base × estresse, sensibilidade e premissas."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402
import formatos  # noqa: E402

from dadosmercadoestr.cenarios import base, estresse, nucleo, saida  # noqa: E402

ANOS = base.ANOS
COL_VALOR = saida.COLUNAS_VALOR


@st.cache_data(ttl=comum.TTL, show_spinner=False)
def episodios(raiz: str) -> tuple[list[dict], str]:
    """([{id, nome, janela}], id do episódio padrão do config.yaml)."""
    eps = estresse.carregar_episodios(Path(raiz) / "cenarios" / "episodios.yaml")
    cfg = estresse.carregar_config(Path(raiz) / "cenarios" / "config.yaml")
    return ([{"id": e.id, "nome": e.nome, "janela": f"{e.inicio:%m/%Y} a {e.fim:%m/%Y}"} for e in eps],
            cfg["episodio_icaap"])


@st.cache_data(ttl=comum.TTL, show_spinner="Calculando os cenários…")
def calcular(raiz: str, episodio: str, severidade: float, trava: bool) -> dict:
    """`nucleo.gerar` sobre os parquets de data/export (sem DuckDB); devolve só dados simples."""
    cat = comum.catalogo(raiz)
    dados = {k: comum.ler_serie(raiz, k) for k in base.ids_necessarios(cat)}
    res = nucleo.gerar(
        dados, episodio, severidade, trava, catalogo=cat,
        episodios=estresse.carregar_episodios(Path(raiz) / "cenarios" / "episodios.yaml"),
        config=estresse.carregar_config(Path(raiz) / "cenarios" / "config.yaml"),
    )
    return {
        "tabela": res.tabela, "sensibilidade": res.sensibilidade, "metadados": res.metadados,
        "historico": res.historico, "satelites": saida.resumo_satelites(res.equacoes),
        "favoravel": saida.lado_favoravel(res.tabela), "por_replay": res.estresse.por_replay,
        "justificativa": res.justificativa, "data_focus": res.data_focus,
        "vintage": res.vintage, "spread": res.spread_divida,
    }


def tabela_formatada(tabela: pd.DataFrame, cat: dict) -> pd.DataFrame:
    """Indicador | Unidade | por ano: base, estresse e Δ (estresse − base: p.p./p.b. nas taxas,
    % nos níveis). Cada linha no formato do indicador no catálogo."""
    linhas = {c: [] for c in ("Indicador", "Unidade")}
    for a in ANOS:
        for c in (f"{a} base", f"{a} estresse", f"Δ {a}"):
            linhas[c] = []
    for _, l in tabela.iterrows():
        ind = cat.get(l["indicador"])
        linhas["Indicador"].append(l["nome"])
        linhas["Unidade"].append(l["unidade"])
        for a in ANOS:
            b, e = l[f"{a}_base"], l[f"{a}_estresse"]
            if ind is None:  # fora do catálogo: sem formato definido
                texto_b, texto_e, texto_d = comum.num(b), comum.num(e), comum.num(e - b, 3, True)
            else:
                texto_b, texto_e = comum.fmt_ind(ind, b), comum.fmt_ind(ind, e)
                texto_d = formatos.variacao(e, b, ind.formato, ind.escala_origem, ind.bp_de_pct,
                                            diferenca=not (b > 0 and e > 0))[0]
            linhas[f"{a} base"].append(texto_b)
            linhas[f"{a} estresse"].append(texto_e)
            linhas[f"Δ {a}"].append(texto_d)
    out = pd.DataFrame(linhas)
    out["Sinalização"] = tabela["sinalizacao"].to_numpy()
    return out


def estilo_tabela(mostra: pd.DataFrame, tabela: pd.DataFrame):
    """Números à direita, estresse em destaque e Δ colorido pelo sentido adverso do indicador."""
    cols_num = [c for c in mostra if c[:1].isdigit() or c.startswith("Δ")]
    cols_est = [c for c in mostra if c.endswith("estresse")]
    cols_d = [c for c in mostra if c.startswith("Δ")]
    adverso = tabela["adverso"].tolist()

    def cor_delta(col: pd.Series):
        a = int(col.name[2:])
        out = []
        for i, v in enumerate(col):
            d = tabela[f"{a}_estresse"].iloc[i] - tabela[f"{a}_base"].iloc[i]
            cor = formatos.COR_HEX[formatos.seta_cor(d, adverso[i])[1]]
            out.append(f"color: {cor}; font-weight: 600")
        return out

    return (mostra.style.set_properties(subset=cols_num, **{"text-align": "right"})
            .set_properties(subset=cols_est, **{"color": comum.DESTAQUE, "font-weight": "600"})
            .apply(cor_delta, subset=cols_d))


def figura(tabela: pd.DataFrame, historico: pd.DataFrame, rotulos: dict) -> go.Figure:
    chaves = [k for k, _ in saida.FIGURA]
    fig = make_subplots(rows=4, cols=2, subplot_titles=[rotulos[k] for k in chaves],
                        vertical_spacing=0.14, horizontal_spacing=0.08)
    linhas = tabela.set_index("indicador")
    cat = comum.por_id(comum.raiz())
    for n, k in enumerate(chaves):
        r, c = n // 2 + 1, n % 2 + 1
        h = historico.loc[k].dropna()
        ind = cat[k]
        ligacao = [h.index[-1], *ANOS]
        fator, eixo = comum.eixo_ind(ind, np.r_[h.to_numpy(float), linhas.loc[k, COL_VALOR].to_numpy(float)])
        fig.add_scatter(x=h.index, y=h.to_numpy(float) * fator, row=r, col=c, name="Histórico",
                        line=dict(color=comum.CINZA, width=2), legendgroup="h", showlegend=n == 0,
                        customdata=comum.textos_hover(ind, h.to_numpy(float)), hovertemplate="%{customdata}")
        for cen, nome, cor, traco in (("base", "Base", "#000000", "solid"),
                                      ("estresse", "Estresse", comum.DESTAQUE, "dash")):
            y = [h.iloc[-1], *(linhas.at[k, f"{a}_{cen}"] for a in ANOS)]
            fig.add_scatter(x=ligacao, y=np.asarray(y, float) * fator, row=r, col=c, name=nome, legendgroup=cen,
                            showlegend=n == 0, line=dict(color=cor, dash=traco, width=2),
                            mode="lines+markers", marker=dict(size=5),
                            customdata=comum.textos_hover(ind, y), hovertemplate="%{customdata}")
        fig.update_yaxes(row=r, col=c, **eixo)
    comum.layout_plotly(fig, 900)
    fig.update_layout(hovermode="x")
    fig.update_xaxes(dtick=1)
    comum.titulos_no_painel(fig)
    fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=1.0, yanchor="bottom"),
                      margin=dict(t=70))
    return fig


comum.cabecalho("Cenários 2027–2029", "Tabela ICAAP: base (Focus + satélites) contra estresse de um episódio histórico.")
raiz = comum.raiz()
lista, padrao = episodios(raiz)
por_id = {e["id"]: e for e in lista}

c1, c2, c3 = st.columns([2, 2, 1])
episodio = c1.selectbox("Episódio de estresse", [e["id"] for e in lista],
                        index=[e["id"] for e in lista].index(padrao),
                        format_func=lambda k: f"{por_id[k]['nome']} ({por_id[k]['janela']})")
severidade = c2.slider("Severidade", 0.5, 2.0, 1.0, 0.1,
                       help="Multiplica os choques do episódio (1,0 = o realizado).")
trava = c3.checkbox("Trava de adversidade", value=True,
                    help="Choque acumulado = o mais adverso já atingido no episódio.")


def mostra_ultimo_export(motivo: str) -> None:
    """Dados incompletos: avisa e mostra a última tabela exportada pelo CI, se houver."""
    st.error(motivo)
    ultimo = comum.ler_arquivo(raiz, "cenarios/cenarios_latest.parquet")
    if ultimo is not None:
        st.caption("Última tabela exportada pelo CI (episódio e severidade do config.yaml):")
        mostra = tabela_formatada(ultimo, comum.por_id(raiz))
        st.dataframe(estilo_tabela(mostra, ultimo), hide_index=True, use_container_width=True)
    st.stop()


try:
    r = calcular(raiz, episodio, float(severidade), bool(trava))
except Exception as exc:
    faltam = [k for k in base.ids_necessarios(comum.catalogo(raiz)) if comum.ler_ultima(raiz, k).empty]
    dica = (" Sem dados em data/export (o CI as cria na próxima atualização): " + ", ".join(faltam)
            if faltam else "")
    mostra_ultimo_export(f"Não foi possível calcular os cenários com os dados atuais: {exc}.{dica}")

aba_tab, aba_sens, aba_prem = st.tabs(["Base × estresse", "Sensibilidade", "Premissas e metadados"])

with aba_tab:
    tabela = r["tabela"]
    st.caption(f"Focus de {formatos.fmt_data(r['data_focus'])} · severidade {comum.num(severidade, 1)} · "
               f"trava {'ligada' if trava else 'desligada'}")
    mostra = tabela_formatada(tabela, comum.por_id(raiz))
    st.dataframe(estilo_tabela(mostra, tabela), hide_index=True, use_container_width=True, height=620)
    sem = int(tabela[[f"{a}_estresse" for a in ANOS]].isna().any(axis=1).sum())
    if sem:
        st.caption(f"{sem} indicadores sem estresse (—): sem satélite nem driver; veja a coluna Sinalização.")
    if not r["favoravel"].empty:
        st.warning("Estresse do lado favorável da base: " + ", ".join(r["favoravel"]["indicador"]))
    st.download_button("Baixar tabela (CSV)", tabela.to_csv(index=False).encode("utf-8"),
                       file_name=f"cenarios_{episodio}_sev{severidade:.1f}.csv", mime="text/csv")
    st.subheader("Base e estresse")
    rotulos = {k: t.replace(r"\$", "$") for k, t in saida.FIGURA}
    st.plotly_chart(figura(tabela, r["historico"], rotulos), use_container_width=True)

with aba_sens:
    st.write(f"PIB acumulado em 3 anos e variáveis-chave em 2029, base e os {len(lista)} episódios "
             f"(severidade {comum.num(severidade, 1)}, trava {'ligada' if trava else 'desligada'}).")
    sens = r["sensibilidade"]
    cat = comum.por_id(raiz)
    rot = {"episodio": "Episódio", "nome": "Nome", "janela": "Janela", "escolhido": "Escolhido",
           "pib_acum_3a": "PIB acum. 3 anos", "ipca_2029": "IPCA 2029", "selic_2029": "Selic 2029",
           "cambio_2029": "Câmbio 2029", "inad_pf_2029": "Inad. PF 2029", "inad_pj_2029": "Inad. PJ 2029",
           "desemprego_2029": "Desemprego 2029"}
    ind_col = {"pib_acum_3a": "pib_real_aa", "ipca_2029": "ipca", "selic_2029": "selic_meta",
               "cambio_2029": "ptax", "inad_pf_2029": "inad_pf_livres", "inad_pj_2029": "inad_pj_livres",
               "desemprego_2029": "desemprego"}
    fmt = sens.copy()
    for col, k in ind_col.items():
        fmt[col] = fmt[col].map(lambda v, k=k: comum.fmt_ind(cat[k], v))
    fmt = fmt.rename(columns=rot)
    st.dataframe(fmt.style.set_properties(subset=list(fmt.columns[4:]), **{"text-align": "right"}),
                 hide_index=True, use_container_width=True)
    pib = cat["pib_real_aa"]
    barras = go.Figure(go.Bar(
        x=sens["nome"], y=sens["pib_acum_3a"],
        marker_color=[comum.DESTAQUE if e == episodio else comum.CINZA_CLARO for e in sens["episodio"]],
        customdata=comum.textos_hover(pib, sens["pib_acum_3a"]), hovertemplate="%{customdata}"))
    barras.update_layout(title=dict(text="PIB acumulado em 3 anos", font=dict(size=14)))
    comum.layout_plotly(barras, 340)
    barras.update_yaxes(**comum.eixo_ind(pib)[1])
    barras.update_layout(hovermode="closest")
    st.plotly_chart(barras, use_container_width=True)

with aba_prem:
    st.subheader("Episódio")
    ep = por_id[episodio]
    st.markdown(f"**{ep['nome']}** · janela {ep['janela']}")
    st.write(r["justificativa"])
    st.subheader("Metadados")
    meta = r["metadados"].rename(columns={"campo": "Campo", "valor": "Valor"}).astype(str)
    st.table(meta.set_index("Campo"))
    st.subheader("Equações satélite")
    sat = r["satelites"].rename(columns={
        "indicador": "Indicador", "regressores": "Regressores", "n": "n", "r2": "R²",
        "sinais": "Sinais", "esperados": "Esperados", "descartadas": "Descartadas"})
    sat["R²"] = sat["R²"].map(lambda v: comum.num(v, 3))
    st.dataframe(sat, hide_index=True, use_container_width=True)
    ult = comum.ler_metadados(raiz)
    if ult:
        st.caption(f"Última exportação do CI: {ult['gerado_em']} · episódio {ult['episodio']['id']} · "
                   f"severidade {comum.num(ult['severidade'], 1)}")
