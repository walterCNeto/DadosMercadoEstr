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
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dadosmercadoestr import catalog, config, quality  # noqa: E402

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
def num(x, casas: int = 3, sinal: bool = False) -> str:
    """1.234,567 (ponto de milhar, vírgula decimal); NaN vira “—”."""
    if x is None or pd.isna(x):
        return "—"
    s = f"{x:{'+' if sinal else ''},.{casas}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def data_pt(d, freq: str = "D") -> str:
    d = pd.Timestamp(d)
    if freq == "M":
        return f"{d:%m/%Y}"
    if freq == "Q":
        return f"{(d.month - 1) // 3 + 1}º tri/{d.year}"
    if freq == "A":
        return f"{d.year}"
    return f"{d:%d/%m/%Y}"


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
def taxa_like(unidade: str) -> bool:
    return unidade.startswith("%") or unidade in ("pp", "p.p.", "pontos-base")


def referencia(s: pd.Series, alvo: pd.Timestamp, tolerancia: int):
    """Última observação em ou antes de `alvo`, se dentro da `tolerancia` (dias); senão None."""
    antes = s[s.index <= alvo]
    if antes.empty or (alvo - antes.index[-1]).days > tolerancia:
        return None
    return float(antes.iloc[-1])


def variacao(s: pd.Series, freq: str, unidade: str, meses: int):
    """(texto, número) da variação contra `meses` atrás: diferença (taxas e séries com zero ou
    negativos) ou % (níveis).

    Δ mês só existe para séries diárias, semanais e mensais.
    """
    if meses == 1 and freq not in ("D", "W", "M"):
        return "n/d", None
    ref = referencia(s, s.index[-1] - pd.DateOffset(months=meses), TOLERANCIA[freq])
    if ref is None:
        return "n/d", None
    ultimo = float(s.iloc[-1])
    if taxa_like(unidade):
        d = ultimo - ref
        suf = " p.b." if unidade == "pontos-base" else " p.p."
        return num(d, 3, True) + suf, d
    if (s <= 0).any():  # saldos e séries que cruzam zero: variação relativa não faz sentido
        d = ultimo - ref
        return f"{num(d, 3, True)} {unidade}", d
    d = (ultimo / ref - 1) * 100
    return num(d, 3, True) + "%", d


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


def cartao(ind, s: pd.Series, hoje: date | None = None) -> str:
    """HTML de um cartão do painel (em uma linha, para o markdown não o ler como código)."""
    cor, dias, limite = frescor(ind.frequencia, s.index[-1], ind.status, hoje)
    d1, _ = variacao(s, ind.frequencia, ind.unidade, 1)
    d12, _ = variacao(s, ind.frequencia, ind.unidade, 12)
    dica = html.escape(f"{STATUS_TXT[cor]}: {dias} dias desde a última data (limite {limite})")
    aviso = " · proxy" if ind.status == "proxy" else " · série encerrada" if ind.status == "historico" else ""
    return (
        f'<div class="cartao"><div class="topo"><span class="nome" title="{html.escape(ind.nome)}">'
        f'{html.escape(ind.nome)}</span><span class="dot" title="{dica}" '
        f'style="background:{STATUS_COR[cor]}"></span></div>'
        f'<div class="valor">{num(s.iloc[-1])} <small>{html.escape(ind.unidade)}</small></div>'
        f'<div class="data">{data_pt(s.index[-1], ind.frequencia)} · {FREQ_TXT[ind.frequencia]}{aviso}</div>'
        f'<div class="deltas"><span>Δ mês <b>{d1}</b></span><span>Δ 12m <b>{d12}</b></span></div>'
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


def layout_plotly(fig, altura: int = 420):
    """Visual sóbrio: fundo branco, grade cinza clara, números pt-BR."""
    fig.update_layout(
        height=altura, margin=dict(l=10, r=10, t=30, b=10), plot_bgcolor="white",
        paper_bgcolor="white", font=dict(color=CINZA_ESCURO, size=12), separators=",.",
        legend=dict(orientation="h", y=-0.15), hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=CINZA_CLARO, hoverformat="%d/%m/%Y")
    fig.update_yaxes(gridcolor="#EAEAEA", zeroline=False, tickformat=",.3~f")
    return fig
