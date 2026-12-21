"""Leitura do store e agregação em anos (ou blocos de 12 meses)."""

from pathlib import Path

import numpy as np
import pandas as pd

from .. import config

# tolerância para considerar que uma série diária cobre o início/fim do bloco
FOLGA_DIARIA = pd.Timedelta(days=15)


def carregar(ids, db_path: Path | None = None, export_dir: Path | None = None):
    """(séries {id: Series indexada por data}, maior vintage_ts usada)."""
    from ..store import Store  # duckdb só aqui: o núcleo puro (app) não o usa

    export_dir = export_dir or config.export_dir()
    series, vintage = {}, None
    with Store(db_path or config.db_path()) as store:
        for key in ids:
            store.restore(key, export_dir)
            df = store.latest(key)
            series[key] = pd.Series(
                df["value"].to_numpy(float), index=pd.DatetimeIndex(df["date"])
            )
            if len(df):
                ts = df["vintage_ts"].max()
                vintage = ts if vintage is None else max(vintage, ts)
    return series, vintage


def _agrega(valores: np.ndarray, como: str) -> float:
    if como == "fim":
        return float(valores[-1])
    if como == "media":
        return float(valores.mean())
    if como == "soma":
        return float(valores.sum())
    if como == "composta":
        return float((np.prod(1 + valores / 100) - 1) * 100)
    raise ValueError(f"agregação desconhecida: {como!r}")


def agregar(
    s: pd.Series, como: str, freq: str, inicio: pd.Timestamp, meses: int = 12
) -> float:
    """Valor do bloco de `meses` meses iniciado em `inicio`; NaN se incompleto.

    `fim` só exige dado no último período; as demais exigem o bloco inteiro.
    """
    fim = inicio + pd.DateOffset(months=meses)
    bloco = s[(s.index >= inicio) & (s.index < fim)].dropna()
    if bloco.empty:
        return np.nan
    if freq in ("M", "Q"):
        meses_freq, meses_bloco = (1 if freq == "M" else 3), meses
        cobre_fim = bloco.index[-1] >= fim - pd.DateOffset(months=meses_freq)
        completo = len(bloco) == meses_bloco // meses_freq
    else:
        cobre_fim = bloco.index[-1] >= fim - FOLGA_DIARIA
        completo = cobre_fim and bloco.index[0] <= inicio + FOLGA_DIARIA
    if not (cobre_fim if como == "fim" else completo):
        return np.nan
    return _agrega(bloco.to_numpy(), como)


def anual(s: pd.Series, como: str, freq: str, anos) -> pd.Series:
    """Anos civis."""
    valores = [agregar(s, como, freq, pd.Timestamp(year=a, month=1, day=1)) for a in anos]
    return pd.Series(valores, index=list(anos), dtype=float)


def trimestral(s: pd.Series, como: str, freq: str, inicio: int, fim: int) -> pd.Series:
    """Trimestres de `inicio` a `fim` (anos), índice PeriodIndex; incompleto = NaN."""
    trimestres = pd.period_range(f"{inicio}Q1", f"{fim}Q4", freq="Q")
    valores = [agregar(s, como, freq, p.start_time, meses=3) for p in trimestres]
    return pd.Series(valores, index=trimestres, dtype=float)


def anualizar(q: pd.Series, como: str) -> pd.Series:
    """Série trimestral (PeriodIndex) em anual; ano sem 4 trimestres vira NaN."""
    saida = {}
    for ano, g in q.groupby(q.index.year):
        v = g.to_numpy(float)
        saida[ano] = np.nan if len(v) < 4 or np.isnan(v).any() else _agrega(v, como)
    return pd.Series(saida, dtype=float)


def ultimos_12m(s: pd.Series, como: str) -> float:
    """Ano móvel encerrado no último dado (estimativa do ano corrente)."""
    s = s.dropna()
    if s.empty:
        return np.nan
    bloco = s[s.index > s.index[-1] - pd.DateOffset(months=12)]
    return _agrega(bloco.to_numpy(), como)
