"""Dados sintéticos para os testes do núcleo de cenários e do app.

Gera, para todo indicador do catálogo, um parquet com o formato de `data/export` (date,
value, vintage_ts, source) em uma raiz `DME_HOME` temporária (catálogo e YAML de cenários
copiados do repositório). Os valores são determinísticos e só precisam ser plausíveis.
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from dadosmercadoestr import catalog

REPO = Path(__file__).resolve().parents[1]
VINTAGE = pd.Timestamp("2026-12-18 12:00:00")
HOJE = pd.Timestamp("2026-12-18")
FOCUS_NIVEL = {  # prefixo -> (valor inicial, passo por horizonte)
    "ipca": (4.5, -0.2), "pib": (1.5, 0.2), "selic": (13.0, -1.0), "cambio": (5.5, 0.05),
    "primario": (-0.3, 0.1), "dbgg": (85.0, 3.0), "balanca": (80.0, 3.0),
}
NIVEL_ID = {  # nível médio por id; o resto sai da unidade
    "ptax": 4.0, "selic_meta": 12.0, "selic_diaria": 0.045, "ipca": 0.5, "ipca_livres": 0.5,
    "igpm": 0.6, "pib_real_aa": 2.0, "pib_real_tri": 0.4, "pib_eua": 2.5, "desemprego": 9.0,
    "dbgg_pib": 70.0, "primario_pib": 0.5, "primario_rs": 5000.0, "pib_nominal_12m": 8e6,
    "embi_br": 300.0, "fed_funds": 3.0, "ust10": 3.5, "vix": 20.0, "cds_5a": 2.5,
    "eurusd": 1.1, "crb": 300.0, "ibovespa": 80000.0, "sp500": 3000.0,
}
DERIVADAS = {"primario_rs_sup", "primario_pib_sup", "ptax_media_mensal", "icbr_usd"}


def _datas(freq: str, fim: pd.Timestamp) -> pd.DatetimeIndex:
    if freq == "D":
        return pd.bdate_range("2000-01-03", fim)
    if freq == "W":
        return pd.date_range("2000-01-03", fim, freq="W-MON")
    if freq == "Q":
        return pd.date_range("2000-01-01", "2026-07-01", freq="QS")
    if freq == "A":
        return pd.date_range("2000-01-01", fim, freq="YS")
    return pd.date_range("2000-01-01", "2026-10-01", freq="MS")


def _serie(ind, rng: np.random.Generator) -> pd.Series:
    idx = _datas(ind.frequencia, HOJE)
    t = np.arange(len(idx)) / max(len(idx), 1)
    nivel = NIVEL_ID.get(ind.id)
    taxa = ind.unidade.startswith("%") or ind.unidade in ("pp", "pontos-base")
    if nivel is None:
        nivel = 20.0 if taxa else 100.0
    ciclo = np.sin(2 * np.pi * (3.5 * t + hash(ind.id) % 7 / 7))
    if taxa or ind.id in ("primario_rs", "primario_pib"):
        v = nivel * (1 + 0.25 * ciclo) + rng.normal(0, 0.05 * nivel, len(idx))
    else:  # níveis: caminhada geométrica suave, sempre positiva
        v = nivel * np.exp(0.4 * ciclo + np.cumsum(rng.normal(0, 0.01, len(idx))) * 0.3)
    return pd.Series(v, index=idx)


def series_sinteticas() -> dict:
    """{id: Series} para todo o catálogo (inclui Focus)."""
    rng = np.random.default_rng(42)
    cat = {i.id: i for i in catalog.load()}
    out = {}
    for key, ind in cat.items():
        if key.startswith("focus_") or key in DERIVADAS:
            continue
        out[key] = _serie(ind, rng)
    out["primario_rs_sup"] = -out["primario_rs"]
    out["primario_pib_sup"] = -out["primario_pib"]
    px = out["ptax"]
    mensal = px[px.index < px.index[-1].replace(day=1)].resample("MS").mean().dropna()
    out["ptax_media_mensal"] = mensal
    out["icbr_usd"] = (out["crb"].resample("MS").mean() / mensal).dropna()
    pesquisas = pd.date_range("2025-12-29", HOJE, freq="W-MON")
    for key, ind in cat.items():
        if not key.startswith("focus_"):
            continue
        prefixo = key.rsplit("_a", 1)[0].removeprefix("focus_top5_").removeprefix("focus_")
        h = int(key.rsplit("_a", 1)[1])
        v0, passo = FOCUS_NIVEL[prefixo]
        ruido = rng.normal(0, 0.02 * abs(v0) + 0.01, len(pesquisas)).cumsum() * 0.2
        out[key] = pd.Series(v0 + passo * h + ruido, index=pesquisas)
    return out


def com_vintages(s: pd.Series, id_: str) -> pd.DataFrame:
    df = pd.DataFrame({"date": s.index, "value": s.to_numpy(), "vintage_ts": VINTAGE,
                       "source": "sintetico"})
    if id_ == "ipca":  # algumas revisões, para o toggle de vintages
        velho = df.tail(3).copy()
        velho["value"] += 0.1
        velho["vintage_ts"] = VINTAGE - pd.Timedelta(days=30)
        df = pd.concat([velho, df]).sort_values(["date", "vintage_ts"]).reset_index(drop=True)
    return df


def criar_raiz(raiz: Path) -> Path:
    """Cria `raiz` (para DME_HOME) com catálogo, YAML de cenários e data/export sintético."""
    (raiz / "catalog").mkdir(parents=True)
    shutil.copy(REPO / "catalog" / "indicators.yaml", raiz / "catalog" / "indicators.yaml")
    shutil.copytree(REPO / "cenarios", raiz / "cenarios", ignore=shutil.ignore_patterns("output"))
    export = raiz / "data" / "export"
    export.mkdir(parents=True)
    for key, s in series_sinteticas().items():
        com_vintages(s, key).to_parquet(export / f"{key}.parquet", index=False)
    return raiz
