"""BCB SGS. Consultas em janelas de 10 anos (limite das séries diárias)."""

from datetime import date, datetime, timedelta

from .. import http
from .base import to_frame

URL = "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{}/dados"


def windows(start: date, end: date, years: int = 10):
    while start <= end:
        try:
            limit = start.replace(year=start.year + years)
        except ValueError:  # 29/02
            limit = start.replace(year=start.year + years, day=28)
        stop = min(limit - timedelta(days=1), end)
        yield start, stop
        start = stop + timedelta(days=1)


def fetch(codigo: str, start: date, end: date):
    rows = []
    for ini, fim in windows(start, end):
        params = {
            "formato": "json",
            "dataInicial": ini.strftime("%d/%m/%Y"),
            "dataFinal": fim.strftime("%d/%m/%Y"),
        }
        # 404 = janela sem observações
        rows += (
            http.request(
                "GET", URL.format(codigo), params=params, empty_status=(404,)
            )
            or []
        )
    dates = [datetime.strptime(r["data"], "%d/%m/%Y") for r in rows]
    return to_frame(dates, [r["valor"] for r in rows], start, end)
