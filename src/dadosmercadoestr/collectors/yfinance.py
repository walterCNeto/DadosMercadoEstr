"""Yahoo Finance (fechamento). O pregão do dia, ainda parcial, é descartado."""

from datetime import date, timedelta

import yfinance as yf

from .base import to_frame


def fetch(codigo: str, start: date, end: date):
    last = min(end, date.today() - timedelta(days=1))
    hist = yf.Ticker(codigo).history(
        start=start.isoformat(),
        end=(last + timedelta(days=1)).isoformat(),
        auto_adjust=False,
    )
    if hist.empty:
        return to_frame([], [], start, last)
    return to_frame(
        [ts.date() for ts in hist.index], hist["Close"].round(6).tolist(), start, last
    )
