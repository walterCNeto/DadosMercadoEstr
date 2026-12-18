"""Ipeadata OData v4."""

from datetime import date

from .. import http
from .base import to_frame

URL = "http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{}')"


def fetch(codigo: str, start: date, end: date):
    rows = http.request("GET", URL.format(codigo))["value"]
    # VALDATA traz fuso (às vezes malformado): usa só AAAA-MM-DD
    return to_frame(
        [r["VALDATA"][:10] for r in rows],
        [r.get("VALVALOR") for r in rows],
        start,
        end,
    )
