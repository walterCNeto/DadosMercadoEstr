"""Cenários 2027–2029: tabela ICAAP base × estresse, sensibilidade e premissas."""

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402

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


def tabela_formatada(tabela: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Indicador": tabela["nome"], "Unidade": tabela["unidade"]})
    for a in ANOS:
        out[f"{a} base"] = tabela[f"{a}_base"].map(comum.num)
        out[f"{a} estresse"] = tabela[f"{a}_estresse"].map(comum.num)
    out["Sinalização"] = tabela["sinalizacao"]
    return out


def figura(tabela: pd.DataFrame, historico: pd.DataFrame, rotulos: dict) -> go.Figure:
    chaves = [k for k, _ in saida.FIGURA]
    fig = make_subplots(rows=4, cols=2, subplot_titles=[rotulos[k] for k in chaves],
                        vertical_spacing=0.09, horizontal_spacing=0.08)
    linhas = tabela.set_index("indicador")
    for n, k in enumerate(chaves):
        r, c = n // 2 + 1, n % 2 + 1
        h = historico.loc[k].dropna()
        ligacao = [h.index[-1], *ANOS]
        fig.add_scatter(x=h.index, y=h.to_numpy(), row=r, col=c, name="histórico",
                        line=dict(color=comum.CINZA, width=2), legendgroup="h", showlegend=n == 0,
                        hovertemplate="%{y:,.3f}")
        for cen, cor, traco in (("base", comum.CINZA_ESCURO, "solid"), ("estresse", comum.DESTAQUE, "dash")):
            y = [h.iloc[-1], *(linhas.at[k, f"{a}_{cen}"] for a in ANOS)]
            fig.add_scatter(x=ligacao, y=y, row=r, col=c, name=cen, legendgroup=cen, showlegend=n == 0,
                            line=dict(color=cor, dash=traco, width=2), mode="lines+markers",
                            marker=dict(size=5), hovertemplate="%{y:,.3f}")
    comum.layout_plotly(fig, 900)
    fig.update_layout(hovermode="x")
    fig.update_xaxes(dtick=1)
    fig.update_annotations(font=dict(size=12), xanchor="left", x=0)  # títulos à esquerda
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
        st.dataframe(tabela_formatada(ultimo), hide_index=True, use_container_width=True)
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
    st.caption(f"Focus de {comum.data_pt(r['data_focus'])} · severidade {comum.num(severidade, 1)} · "
               f"trava {'ligada' if trava else 'desligada'}")
    mostra = tabela_formatada(tabela)
    cols_est = [c for c in mostra if c.endswith("estresse")]
    st.dataframe(mostra.style.set_properties(subset=cols_est, **{"color": comum.DESTAQUE, "font-weight": "600"}),
                 hide_index=True, use_container_width=True, height=620)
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
    rot = {"episodio": "Episódio", "nome": "Nome", "janela": "Janela", "escolhido": "Escolhido",
           "pib_acum_3a": "PIB acum. 3 anos (%)", "ipca_2029": "IPCA 2029 (%)",
           "selic_2029": "Selic 2029 (%)", "cambio_2029": "Câmbio 2029 (R$/US$)",
           "inad_pf_2029": "Inad. PF 2029 (%)", "inad_pj_2029": "Inad. PJ 2029 (%)",
           "desemprego_2029": "Desemprego 2029 (%)"}
    fmt = sens.rename(columns=rot)
    for c in fmt.columns[4:]:
        fmt[c] = fmt[c].map(comum.num)
    st.dataframe(fmt, hide_index=True, use_container_width=True)
    barras = go.Figure(go.Bar(
        x=sens["nome"], y=sens["pib_acum_3a"],
        marker_color=[comum.DESTAQUE if e == episodio else comum.CINZA_CLARO for e in sens["episodio"]],
        hovertemplate="%{y:,.3f}%"))
    barras.update_layout(title=dict(text="PIB acumulado em 3 anos (%)", font=dict(size=14)))
    comum.layout_plotly(barras, 340)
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
