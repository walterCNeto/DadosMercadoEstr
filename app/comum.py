"""Leitura dos dados (só `data/export`), formatação pt-BR e estilo do app.

Sem DuckDB e sem rede: tudo vem dos parquets/JSON versionados pelo CI.
"""

import html
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# o pacote não precisa estar instalado (Streamlit Cloud só instala o requirements.txt)
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import formatos  # noqa: E402
from dadosmercadoestr import catalog, config, quality  # noqa: E402

num = formatos.num  # números sem catálogo (R², durações)
TTL = 3600
CINZA_ESCURO, CINZA, CINZA_CLARO, DESTAQUE = "#2B2B2B", "#8A8A8A", "#C9C9C9", "#0F5C8C"
# séries sobrepostas: o destaque e tons de cinza, distinguidos também pelo traço
CORES = [DESTAQUE, CINZA_ESCURO, "#8A8A8A", "#B5B5B5"]
TRACOS = ["solid", "solid", "dash", "dot"]
STATUS_COR = {"verde": "#5B8C5A", "amarelo": "#C9A227", "vermelho": "#B5483A", "cinza": "#B5B5B5"}
STATUS_TXT = {"verde": "em dia", "amarelo": "atenção", "vermelho": "atrasada", "cinza": "encerrada"}
ROTULO_BLOCO = {"BRA": "Brasil", "EXT": "Externo"}
FREQ_TXT = {"D": "diária", "W": "semanal", "M": "mensal", "Q": "trimestral", "A": "anual"}
# tolerância (dias) para achar a observação de referência de Δ mês e Δ 12m
TOLERANCIA = {"D": 10, "W": 14, "M": 20, "Q": 50, "A": 200}


# ---------------------------------------------------------------- formatação pt-BR
# toda a formatação mora em formatos.py; aqui só os atalhos que recebem um Indicator do catálogo
def fmt_ind(ind, x, sinal: bool = False) -> str:
    return formatos.fmt_valor(x, ind.formato, ind.escala_origem, ind.bp_de_pct, sinal)


def fmt_dif_ind(ind, d) -> str:
    return formatos.fmt_diferenca(d, ind.formato, ind.escala_origem, ind.bp_de_pct)


def fmt_data(d, ind_ou_freq="D") -> str:
    return formatos.fmt_data(d, getattr(ind_ou_freq, "frequencia", ind_ou_freq))


def textos_hover(ind, valores) -> list[str]:
    """Um texto por ponto (valor formatado) para `customdata`; o hovertemplate usa `%{customdata}`."""
    return [fmt_ind(ind, v) for v in valores]


def eixo_ind(ind, valores=()):
    """(fator, kwargs de update_yaxes) do formato do indicador; plote `y * fator`."""
    return formatos.eixo(ind.formato, ind.escala_origem, ind.bp_de_pct, valores)


def traco(fig, ind, s: pd.Series, fator: float = 1.0, **kw):
    """Linha de `s` no formato do indicador: eixo em `y * fator` e tooltip com o valor formatado."""
    return fig.add_scatter(x=s.index, y=s.to_numpy(float) * fator, customdata=textos_hover(ind, s.to_numpy(float)),
                           hovertemplate="%{customdata}", **kw)


def rotulo_unidade(ind) -> str:
    """Complemento do valor formatado: o que a unidade do catálogo diz além do formato."""
    u = ind.unidade
    if ind.formato == "pct":
        return u[1:].strip() if u.startswith("%") else u
    return u if ind.formato == "indice" and u != "índice" else ""


# ---------------------------------------------------------------- caminhos e dados
def raiz() -> str:
    return str(config.root())


def pasta_export(raiz_: str | None = None) -> Path:
    return Path(raiz_ or raiz()) / "data" / "export"


@st.cache_data(ttl=TTL, show_spinner=False)
def catalogo(raiz_: str) -> list:
    return catalog.load(Path(raiz_) / "catalog" / "indicators.yaml")


def por_id(raiz_: str) -> dict:
    return {i.id: i for i in catalogo(raiz_)}


@st.cache_data(ttl=TTL, show_spinner=False)
def ler_serie(raiz_: str, id_: str) -> pd.DataFrame:
    """date (datetime64), value, vintage_ts, source: todas as vintages; vazio se não há parquet."""
    path = pasta_export(raiz_) / f"{id_}.parquet"
    if not path.exists():
        return pd.DataFrame({"date": pd.to_datetime([]), "value": [], "vintage_ts": pd.to_datetime([]),
                             "source": []})
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    if "vintage_ts" not in df:
        df["vintage_ts"] = pd.NaT
    return df


def ultima_versao(df: pd.DataFrame) -> pd.Series:
    """Série (índice = data) com a última vintage de cada data."""
    if df.empty:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
    df = df.dropna(subset=["value"]).sort_values(["date", "vintage_ts"], na_position="first")
    df = df.drop_duplicates("date", keep="last")
    return pd.Series(df["value"].to_numpy(float), index=pd.DatetimeIndex(df["date"]))


@st.cache_data(ttl=TTL, show_spinner=False)
def ler_ultima(raiz_: str, id_: str) -> pd.Series:
    return ultima_versao(ler_serie(raiz_, id_))


@st.cache_data(ttl=TTL, show_spinner=False)
def ler_arquivo(raiz_: str, nome: str) -> pd.DataFrame | None:
    """Parquet de `data/export` (ou de uma subpasta); None se o CI ainda não o gerou."""
    path = pasta_export(raiz_) / nome
    return pd.read_parquet(path) if path.exists() else None


@st.cache_data(ttl=TTL, show_spinner=False)
def ler_metadados(raiz_: str) -> dict | None:
    path = pasta_export(raiz_) / "cenarios" / "metadados_latest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ---------------------------------------------------------------- cartões
def referencia(s: pd.Series, alvo: pd.Timestamp, tolerancia: int):
    """Última observação em ou antes de `alvo`, se dentro da `tolerancia` (dias); senão None."""
    antes = s[s.index <= alvo]
    if antes.empty or (alvo - antes.index[-1]).days > tolerancia:
        return None
    return float(antes.iloc[-1])


def variacao(s: pd.Series, ind, meses: int):
    """(texto, número) da variação contra `meses` atrás, no formato do indicador: p.p./p.b. para
    taxas, % para níveis (diferença se a série tem zero ou negativos).

    Δ mês só existe para séries diárias, semanais e mensais.
    """
    freq = ind.frequencia
    if meses == 1 and freq not in ("D", "W", "M"):
        return "n/d", None
    ref = referencia(s, s.index[-1] - pd.DateOffset(months=meses), TOLERANCIA[freq])
    if ref is None:
        return "n/d", None
    return formatos.variacao(float(s.iloc[-1]), ref, ind.formato, ind.escala_origem, ind.bp_de_pct,
                             diferenca=bool((s <= 0).any()))


def frescor(freq: str, ultima, status: str, hoje: date | None = None):
    """(cor, dias, limite): verde até 75% do limite de `quality.STALE_DAYS`, amarelo até o
    limite, vermelho acima (o mesmo critério do `stale` do relatório de qualidade)."""
    dias = ((hoje or date.today()) - pd.Timestamp(ultima).date()).days
    limite = quality.STALE_DAYS[freq]
    if status == "historico":
        return "cinza", dias, limite
    return ("verde" if dias <= 0.75 * limite else "amarelo" if dias <= limite else "vermelho"), dias, limite


def sparkline(s: pd.Series, largura: int = 132, altura: int = 30) -> str:
    """SVG com os últimos 24 meses; o último ponto em destaque."""
    s = s[s.index > s.index[-1] - pd.DateOffset(months=24)]
    passo = -(-len(s) // 120)  # série diária: no máximo ~120 pontos, mantendo o último
    if passo > 1:
        s = s.iloc[::-1].iloc[::passo].iloc[::-1]
    if len(s) < 2:
        return ""
    v = s.to_numpy(float)
    lo, hi = v.min(), v.max()
    y = np.full(len(v), altura / 2) if hi == lo else (altura - 3) - (v - lo) / (hi - lo) * (altura - 6)
    x = [3 + i * (largura - 6) / (len(v) - 1) for i in range(len(v))]
    pts = " ".join(f"{a:.1f},{b:.1f}" for a, b in zip(x, y))
    return (f'<svg viewBox="0 0 {largura} {altura}" width="100%" height="{altura}" '
            f'preserveAspectRatio="none"><polyline points="{pts}" fill="none" stroke="{CINZA}" '
            f'stroke-width="1.4" vector-effect="non-scaling-stroke"/>'
            # ponto final: traço de comprimento zero com ponta redonda (não deforma com a escala)
            f'<polyline points="{x[-1]:.1f},{y[-1]:.1f} {x[-1]:.1f},{y[-1]:.1f}" fill="none" '
            f'stroke="{DESTAQUE}" stroke-width="6" stroke-linecap="round" '
            f'vector-effect="non-scaling-stroke"/></svg>')


def delta_html(rotulo: str, texto: str, d, adverso: str) -> str:
    seta, cor = formatos.seta_cor(d, adverso)
    marca = f"{seta} " if seta else ""
    return (f'<span>{rotulo} <b style="color:{formatos.COR_HEX[cor]}">{marca}{html.escape(texto)}</b></span>')


def cartao(ind, s: pd.Series, hoje: date | None = None) -> str:
    """HTML de um cartão do painel (em uma linha, para o markdown não o ler como código)."""
    cor, dias, limite = frescor(ind.frequencia, s.index[-1], ind.status, hoje)
    t1, d1 = variacao(s, ind, 1)
    t12, d12 = variacao(s, ind, 12)
    dica = html.escape(f"{STATUS_TXT[cor]}: {dias} dias desde a última data (limite {limite})")
    aviso = " · proxy" if ind.status == "proxy" else " · série encerrada" if ind.status == "historico" else ""
    un = rotulo_unidade(ind)
    pequeno = f" <small>{html.escape(un)}</small>" if un else ""
    return (
        f'<div class="cartao"><div class="topo"><span class="nome" title="{html.escape(ind.nome)}">'
        f'{html.escape(ind.nome)}</span><span class="dot" title="{dica}" '
        f'style="background:{STATUS_COR[cor]}"></span></div>'
        f'<div class="valor">{html.escape(fmt_ind(ind, s.iloc[-1]))}{pequeno}</div>'
        f'<div class="data">{fmt_data(s.index[-1], ind)} · {FREQ_TXT[ind.frequencia]}{aviso}</div>'
        f'<div class="deltas">{delta_html("Δ mês", t1, d1, ind.adverso)}'
        f'{delta_html("Δ 12m", t12, d12, ind.adverso)}</div>'
        f'<div class="spark">{sparkline(s)}</div></div>'
    )


# ---------------------------------------------------------------- estilo
ESTILO = f"""
<style>
.grade {{display:grid; grid-template-columns:repeat(auto-fill,minmax(230px,1fr)); gap:12px;}}
.cartao {{border:1px solid #DDD; border-radius:6px; padding:10px 12px; background:#FAFAFA;}}
.cartao .topo {{display:flex; justify-content:space-between; align-items:center; gap:8px;}}
.cartao .nome {{font-size:0.78rem; color:#555; white-space:nowrap; overflow:hidden;
  text-overflow:ellipsis;}}
.cartao .dot {{width:10px; height:10px; border-radius:50%; flex:none;}}
.cartao .valor {{font-size:1.35rem; font-weight:600; color:{CINZA_ESCURO}; margin-top:2px;}}
.cartao .valor small {{font-size:0.7rem; font-weight:400; color:#777;}}
.cartao .data {{font-size:0.72rem; color:#777;}}
.cartao .deltas {{display:flex; justify-content:space-between; font-size:0.72rem; color:#555;
  margin-top:4px; gap:6px;}}
.cartao .deltas b {{color:{CINZA_ESCURO}; font-weight:600;}}
.cartao .spark {{margin-top:4px;}}
</style>
"""


def cabecalho(titulo: str, legenda: str = "") -> None:
    st.markdown(ESTILO, unsafe_allow_html=True)
    st.title(titulo)
    if legenda:
        st.caption(legenda)


def titulos_no_painel(fig, y: float = 1.08, tamanho: int = 12):
    """Ancora o título de cada painel (subplot_titles, em ordem linha a linha) no domínio do próprio
    painel, canto superior esquerdo. Nunca force `x` em todas as anotações: empilha a coluna direita
    sobre a esquerda."""
    for n, ann in enumerate(fig.layout.annotations, start=1):
        ann.update(xref=f"x{n if n > 1 else ''} domain", yref=f"y{n if n > 1 else ''} domain",
                   x=0, y=y, xanchor="left", yanchor="bottom", font=dict(size=tamanho))
    return fig


def legenda_no_rodape(fig, margem_b: int = 70):
    """Legenda horizontal no rodapé do contêiner (fora da área de plot, dos títulos e dos ticks)."""
    fig.update_layout(legend=dict(orientation="h", yref="container", y=0.0, yanchor="bottom",
                                  x=0.5, xanchor="center"))
    fig.layout.margin.b = max(margem_b, 60)
    return fig


def _interseca(a: tuple, b: tuple) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def caixas_px(fig, largura: int = 1200) -> dict[str, tuple]:
    """Caixas (x0, y0, x1, y1) em px, com y crescendo para baixo, de títulos de painel, legenda e ticks do
    eixo x inferior. Estimativa (largura de texto ≈ 0,55·fonte por caractere), suficiente para detectar
    colisões grosseiras. Exige `height` e `margin` explícitos (como em `layout_plotly`)."""
    lay = fig.layout
    H = lay.height
    assert H, "figura sem height explícito"
    m = lay.margin
    ml, mr, mt, mb = (v if v is not None else d for v, d in ((m.l, 80), (m.r, 80), (m.t, 100), (m.b, 80)))
    pw, ph = largura - ml - mr, H - mt - mb
    fonte = lay.font.size or 12

    def dom(eixo):
        return eixo.domain or (0, 1)

    xs = {k: v for k, v in lay.to_plotly_json().items() if k.startswith("xaxis")}
    caixas = {}
    for n, ann in enumerate((a for a in lay.annotations if a.text), start=1):
        sufixo = ann.xref.split()[0][1:] if ann.xref and ann.xref.endswith("domain") else str(n if n > 1 else "")
        xa, ya = lay[f"xaxis{sufixo}"], lay[f"yaxis{sufixo}"]
        (x0, x1), (y0, y1) = dom(xa), dom(ya)
        tam = (ann.font.size if ann.font and ann.font.size else fonte)
        ypap = y0 + (ann.y if ann.y is not None else 1) * (y1 - y0)
        base = mt + (1 - ypap) * ph
        xi = ml + (x0 + (ann.x or 0) * (x1 - x0)) * pw
        caixas[f"titulo{n}"] = (xi, base - tam * 1.2, xi + len(ann.text) * tam * 0.55, base)
    if xs:
        base_plot = H - mb
        caixas["ticks"] = (ml, base_plot, ml + pw, base_plot + 25)
    leg = lay.legend
    nomes = [t.name for t in fig.data if t.showlegend is not False and t.name]
    if nomes:
        larg = sum(len(s) * fonte * 0.55 + 40 for s in nomes) + 10
        alt = fonte * 1.2 + 14
        y = leg.y if leg.y is not None else 0
        if leg.yref == "container":
            ytop = H * (1 - y)
        else:
            ytop = mt + (1 - y) * ph
        ancora = leg.yanchor or ("top" if y >= 2 / 3 else "middle" if y >= 1 / 3 else "bottom")
        ytop -= {"bottom": alt, "middle": alt / 2, "top": 0}[ancora]
        xc = (leg.x if leg.x is not None else 1.02)
        xpx = (xc * largura if leg.xref == "container" else ml + xc * pw)
        xl = xpx - {"center": larg / 2, "right": larg, "left": 0, "auto": 0}[leg.xanchor or "left"]
        caixas["legenda"] = (xl, ytop, xl + larg, ytop + alt)
    return caixas


def verifica_geometria(fig, largura: int = 1200) -> dict[str, tuple]:
    """Falha (AssertionError) se títulos, legenda ou ticks se sobrepõem, se algum título sai da figura ou
    invade o domain do painel de cima. Devolve as caixas para diagnóstico."""
    caixas = caixas_px(fig, largura)
    nomes = list(caixas)
    for i, a in enumerate(nomes):
        for b in nomes[i + 1:]:
            assert not _interseca(caixas[a], caixas[b]), f"{a} {tuple(round(v) for v in caixas[a])} × {b} {tuple(round(v) for v in caixas[b])}"
    lay = fig.layout
    H = lay.height
    m = lay.margin
    mt, mb = (m.t if m.t is not None else 100), (m.b if m.b is not None else 80)
    ph = H - mt - mb
    for nome, (x0, y0, x1, y1) in caixas.items():
        assert y0 >= 0 and y1 <= H, f"{nome} fora da figura (y {y0:.0f}–{y1:.0f}, altura {H})"
    # nenhum título pode invadir o domain de qualquer painel (o seu fica logo acima dele)
    for nome, (tx0, ty0, tx1, ty1) in ((k, v) for k, v in caixas.items() if k.startswith("titulo")):
        for chave, eixo in lay.to_plotly_json().items():
            if not chave.startswith("yaxis"):
                continue
            sufixo = chave[5:]
            (y0, y1), (x0, x1) = eixo["domain"], lay[f"xaxis{sufixo}"].domain
            ml = m.l if m.l is not None else 80
            pw = largura - ml - (m.r if m.r is not None else 80)
            painel = (ml + x0 * pw, mt + (1 - y1) * ph, ml + x1 * pw, mt + (1 - y0) * ph)
            assert not _interseca((tx0, ty0, tx1, ty1), painel), f"{nome} invade o domain de yaxis{sufixo}"
    return caixas


def layout_plotly(fig, altura: int = 420):
    """Visual sóbrio: fundo branco, grade cinza clara, números pt-BR (formato do eixo y: `eixo_ind`)."""
    fig.update_layout(
        height=altura, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color=CINZA_ESCURO, size=12), separators=",.",
        legend=dict(orientation="h", y=-0.15), hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=CINZA_CLARO, hoverformat="%d/%m/%y")
    fig.update_yaxes(gridcolor="#EAEAEA", zeroline=False)
    return fig
