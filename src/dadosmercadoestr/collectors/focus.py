"""BCB Focus (Olinda). `codigo` = tipo:indicador:horizonte[:tipoCalculo]

  anual:IPCA:1        mediana anual (base de 30 dias) para o ano corrente+1
  anual:Balança comercial:1:Saldo   idem, filtrando `IndicadorDetalhe`
  top5:Selic:2:L      mediana Top5 (L = longo prazo) para o ano corrente+2

`date` é a data da pesquisa; o ano de referência é ano(date) + horizonte.
"""

from datetime import date
from functools import lru_cache
from urllib.parse import quote

from .. import http
from .base import to_frame

BASE = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
RESOURCES = {
    "anual": "ExpectativasMercadoAnuais",
    "top5": "ExpectativasMercadoTop5Anuais",
}
PAGE = 10000


@lru_cache(maxsize=16)
def _download(resource: str, indicator: str, start: date, end: date) -> tuple:
    """Uma consulta serve todos os horizontes do mesmo indicador."""
    flt = f"Indicador eq '{indicator}' and Data ge '{start}' and Data le '{end}'"
    rows: list[dict] = []
    while True:
        # o Olinda não aceita '+' como espaço: a query é montada à mão
        url = (
            f"{BASE}{resource}?$format=json&$filter={quote(flt)}"
            f"&$orderby=Data&$top={PAGE}&$skip={len(rows)}"
        )
        page = http.request("GET", url)["value"]
        rows += page
        if len(page) < PAGE:
            return tuple(rows)


def fetch(codigo: str, start: date, end: date):
    kind, indicator, horizon, *calc = codigo.split(":")
    horizon = int(horizon)
    detalhe = calc[0] if kind == "anual" and calc else None
    rows = [
        r
        for r in _download(RESOURCES[kind], indicator, start, end)
        if int(r["DataReferencia"]) == int(r["Data"][:4]) + horizon
        and (kind != "anual" or r.get("baseCalculo") == 0)
        and (detalhe is None or r.get("IndicadorDetalhe") == detalhe)
        and (kind != "top5" or r.get("tipoCalculo") == (calc[0] if calc else "L"))
    ]
    return to_frame(
        [r["Data"] for r in rows], [r["Mediana"] for r in rows], start, end
    )
