"""IBGE SIDRA. `codigo` é o caminho da API sem o período, ex.:
t/5932/n1/all/v/6561/c11255/90707
"""

from datetime import date

from .. import http
from .base import to_frame

URL = "https://apisidra.ibge.gov.br/values/{}/p/all"


def fetch(codigo: str, start: date, end: date):
    data = http.request("GET", URL.format(codigo.strip("/")))
    if not data or len(data) < 2:
        return to_frame([], [], start, end)
    header, rows = data[0], data[1:]
    key, label = next(
        (k, v)
        for k, v in header.items()
        if k.endswith("C") and str(v).startswith(("Mês", "Trimestre"))
    )
    step = 3 if label.startswith("Trimestre") else 1
    dates = []
    for r in rows:
        year, period = int(r[key][:4]), int(r[key][4:])
        dates.append(date(year, (period - 1) * step + 1, 1))
    # valores ausentes vêm como "...", "-" ou "X" e são descartados
    return to_frame(dates, [r["V"] for r in rows], start, end)
