"""Testes unitários dos coletores, sem rede."""

from datetime import date

import pandas as pd
import pytest

from dadosmercadoestr import http
from dadosmercadoestr.collectors import (
    comexstat,
    focus,
    fred,
    ipeadata,
    sgs,
    sidra,
    yfinance,
)

START, END = date(2026, 1, 1), date(2026, 6, 30)


def mock(monkeypatch, response):
    calls = []

    def fake(method, url, **kwargs):
        calls.append((url, kwargs))
        return response(url, kwargs) if callable(response) else response

    monkeypatch.setattr(http, "request", fake)
    return calls


def check(df, values):
    assert list(df.columns) == ["date", "value"]
    assert df["value"].tolist() == values


def test_sgs_splits_windows_and_handles_empty(monkeypatch):
    def response(url, kwargs):
        if kwargs["params"]["dataInicial"] == "01/01/2000":
            return None  # 404: janela vazia
        return [{"data": "01/02/2026", "valor": "1.5"}]

    calls = mock(monkeypatch, response)
    df = sgs.fetch("433", date(2000, 1, 1), END)
    assert len(calls) == 3
    check(df, [1.5])
    assert df["date"][0] == pd.Timestamp("2026-02-01")


@pytest.mark.parametrize(
    "label,code,expected",
    [("Trimestre (Código)", "202602", "2026-04-01"), ("Mês (Código)", "202602", "2026-02-01")],
)
def test_sidra(monkeypatch, label, code, expected):
    mock(
        monkeypatch,
        [
            {"V": "Valor", "D3C": label},
            {"V": "2.2", "D3C": code},
            {"V": "...", "D3C": "202601"},
        ],
    )
    df = sidra.fetch("t/1/n1/all", START, END)
    check(df, [2.2])
    assert df["date"][0] == pd.Timestamp(expected)


def focus_row(data, ref, median, **extra):
    return {"Data": data, "DataReferencia": ref, "Mediana": median, **extra}


def test_focus_anual_filters_horizon_and_base(monkeypatch):
    focus._download.cache_clear()
    calls = mock(
        monkeypatch,
        {
            "value": [
                focus_row("2026-03-06", "2027", 4.0, baseCalculo=0),
                focus_row("2026-03-06", "2027", 9.0, baseCalculo=1),
                focus_row("2026-03-06", "2026", 5.0, baseCalculo=0),
            ]
        },
    )
    check(focus.fetch("anual:IPCA:1", START, END), [4.0])
    check(focus.fetch("anual:IPCA:0", START, END), [5.0])
    assert len(calls) == 1 and "%20" in calls[0][0]


def test_focus_anual_filtra_detalhe(monkeypatch):
    focus._download.cache_clear()
    monkeypatch.setattr(
        focus,
        "_download",
        lambda *a: tuple(
            focus_row("2026-03-06", "2027", v, baseCalculo=0, IndicadorDetalhe=d)
            for d, v in (("Exportações", 380.0), ("Saldo", 82.0), ("Importações", 300.0))
        ),
    )
    check(focus.fetch("anual:Balança comercial:1:Saldo", START, END), [82.0])


def test_focus_top5_filters_calculation_type(monkeypatch):
    focus._download.cache_clear()
    mock(
        monkeypatch,
        {
            "value": [
                focus_row("2026-03-06", "2026", 12.0, tipoCalculo="L"),
                focus_row("2026-03-06", "2026", 13.0, tipoCalculo="C"),
            ]
        },
    )
    check(focus.fetch("top5:Selic:0:L", START, END), [12.0])


def test_ipeadata(monkeypatch):
    mock(
        monkeypatch,
        {
            "value": [
                {"VALDATA": "1994-04-29T00:00:00-03: "},
                {"VALDATA": "2026-02-01T00:00:00-03:00", "VALVALOR": 50.0},
            ]
        },
    )
    check(ipeadata.fetch("X", START, END), [50.0])


def test_fred_api(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "k")
    calls = mock(
        monkeypatch,
        {
            "observations": [
                {"date": "2026-01-02", "value": "3.9"},
                {"date": "2026-01-03", "value": "."},
            ]
        },
    )
    check(fred.fetch("DFF", START, END), [3.9])
    assert calls[0][1]["params"]["api_key"] == "k"


def test_fred_csv_fallback(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    mock(monkeypatch, "observation_date,DFF\n2026-01-02,3.9\n2026-01-03,\n")
    check(fred.fetch("DFF", START, END), [3.9])
    mock(monkeypatch, "<html>erro</html>")
    with pytest.raises(ValueError):
        fred.fetch("DFF", START, END)


def test_comexstat_balance(monkeypatch):
    comexstat._flow.cache_clear()

    def response(url, kwargs):
        fob = "30" if kwargs["json"]["flow"] == "export" else "20"
        return {"data": {"list": [{"year": "2026", "monthNumber": "02", "metricFOB": fob}]}}

    calls = mock(monkeypatch, response)
    check(comexstat.fetch("balanca", START, END), [10.0])
    assert calls[0][1]["json"]["period"] == {"from": "2026-01", "to": "2026-12"}


def test_yfinance(monkeypatch):
    class Ticker:
        def __init__(self, symbol):
            pass

        def history(self, **kwargs):
            index = pd.DatetimeIndex(["2026-02-02"], tz="America/Sao_Paulo")
            return pd.DataFrame({"Close": [100.0]}, index=index)

    monkeypatch.setattr(yfinance.yf, "Ticker", Ticker)
    check(yfinance.fetch("^BVSP", START, END), [100.0])


class FakeResponse:
    def __init__(self, status, payload=None):
        self.status_code, self.payload = status, payload

    def json(self):
        return self.payload

    def raise_for_status(self):
        pass


def test_http_retries_then_succeeds(monkeypatch):
    responses = [FakeResponse(503), FakeResponse(429), FakeResponse(200, {"a": 1})]
    monkeypatch.setattr(http.requests, "request", lambda *a, **k: responses.pop(0))
    monkeypatch.setattr("tenacity.nap.time.sleep", lambda s: None)
    assert http.request("GET", "http://x") == {"a": 1}
