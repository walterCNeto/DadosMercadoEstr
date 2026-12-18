"""Checagens de qualidade: staleness, gaps e outliers."""

from datetime import date
from pathlib import Path

import pandas as pd

# idade máxima (dias) da última data de referência, incluindo a defasagem
# normal de publicação
STALE_DAYS = {"D": 10, "W": 21, "M": 120, "Q": 260, "A": 800}
GAP_DAYS = {"D": 10, "W": 14, "M": 45, "Q": 135, "A": 550}
Z_LIMIT = 5.0
Z_WINDOW = 60  # variações anteriores usadas como referência
Z_MIN_PERIODS = 24
COLUMNS = ["indicator_id", "status", "check", "date", "value", "detail"]


def outlier_scores(unit: str, values: pd.Series) -> pd.Series:
    """z-score de cada variação contra as `Z_WINDOW` variações anteriores.

    Taxas (%, pp, pontos-base) usam diff; níveis usam pct_change, salvo séries
    com zero ou negativos (saldos), em que a variação relativa não faz sentido.
    Variações nulas são ignoradas, para séries em degrau (meta Selic).
    """
    is_rate = unit.startswith("%") or unit in ("pp", "p.p.", "pontos-base")
    if is_rate or (values <= 0).any():
        change = values.diff()
    else:
        change = values.pct_change()
    base = change[change.notna() & (change != 0)]
    window = base.rolling(Z_WINDOW, min_periods=Z_MIN_PERIODS)
    # shift: a própria variação não entra na média/desvio que a julga
    mean, std = window.mean().shift(1), window.std().shift(1)
    std = std.where(std > 1e-9 * mean.abs() + 1e-12)  # desvio nulo (ruído de float)
    return ((base - mean) / std).dropna()


def check_series(indicator, df: pd.DataFrame, today: date | None = None) -> list[dict]:
    today = today or date.today()

    def row(check, ref_date=None, value=None, detail=""):
        return {
            "indicator_id": indicator.id,
            "status": indicator.status,
            "check": check,
            "date": ref_date,
            "value": None if value is None else round(float(value), 3),
            "detail": detail,
        }

    if df.empty:
        return [row("sem_dados")]
    s = df.sort_values("date").reset_index(drop=True)
    dates = pd.to_datetime(s["date"])
    out = []

    last = dates.iloc[-1].date()
    age = (today - last).days
    limit = STALE_DAYS[indicator.frequencia]
    if age > limit and indicator.status != "historico":
        out.append(row("stale", last, s["value"].iloc[-1], f"{age} dias (limite {limit})"))

    delta = dates.diff().dt.days
    for i in delta[delta > GAP_DAYS[indicator.frequencia]].index:
        detail = f"{int(delta[i])} dias desde {dates[i - 1].date()}"
        out.append(row("gap", dates[i].date(), s["value"][i], detail))

    z = outlier_scores(indicator.unidade, s["value"])
    for i, score in z[z.abs() > Z_LIMIT].items():
        out.append(row("outlier", dates[i].date(), s["value"][i], f"z={score:.3f}"))
    return out


def report(indicators, store, path: Path, today: date | None = None) -> pd.DataFrame:
    rows = [
        r for ind in indicators for r in check_series(ind, store.latest(ind.id), today)
    ]
    df = pd.DataFrame(rows, columns=COLUMNS)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.3f", encoding="utf-8")
    return df
