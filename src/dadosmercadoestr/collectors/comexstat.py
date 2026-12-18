"""MDIC Comex Stat, US$ FOB mensal. `codigo`: export | import | balanca."""

from datetime import date
from functools import lru_cache

from .. import http
from .base import to_frame

URL = "https://api-comexstat.mdic.gov.br/general"


@lru_cache(maxsize=8)
def _flow(flow: str, ini: str, fim: str) -> dict:
    body = {
        "flow": flow,
        "monthDetail": True,
        "period": {"from": ini, "to": fim},
        "metrics": ["metricFOB"],
    }
    rows = http.request("POST", URL, json=body)["data"]["list"]
    return {
        date(int(r["year"]), int(r["monthNumber"]), 1): float(r["metricFOB"])
        for r in rows
    }


def fetch(codigo: str, start: date, end: date):
    # a API aplica o intervalo de meses dentro de cada ano: 2025-12..2026-12
    # devolveria só dezembro. Pede anos inteiros e filtra depois.
    ini, fim = f"{start.year}-01", f"{end.year}-12"
    if codigo == "balanca":
        exp, imp = _flow("export", ini, fim), _flow("import", ini, fim)
        series = {m: exp[m] - imp[m] for m in exp.keys() & imp.keys()}
    elif codigo in ("export", "import"):
        series = _flow(codigo, ini, fim)
    else:
        raise ValueError(f"codigo comexstat inválido: {codigo}")
    # mês de início entra inteiro, mesmo que start seja no meio dele
    return to_frame(series.keys(), series.values(), start.replace(day=1), end)
