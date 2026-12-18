"""FRED. Usa a API com FRED_API_KEY; sem chave, o CSV público do fredgraph."""

import csv
import io
import logging
import os
from datetime import date

from .. import http
from ..log import event
from .base import to_frame

API = "https://api.stlouisfed.org/fred/series/observations"
CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"


def fetch(codigo: str, start: date, end: date):
    key = os.getenv("FRED_API_KEY")
    if key:
        params = {
            "series_id": codigo,
            "api_key": key,
            "file_type": "json",
            "observation_start": start.isoformat(),
            "observation_end": end.isoformat(),
        }
        obs = http.request("GET", API, params=params)["observations"]
        pairs = [(o["date"], o["value"]) for o in obs]
    else:
        event("fred_sem_chave", logging.WARNING, codigo=codigo, fallback="fredgraph.csv")
        params = {"id": codigo, "cosd": start.isoformat(), "coed": end.isoformat()}
        text = http.request("GET", CSV, params=params, parse="text")
        lines = list(csv.reader(io.StringIO(text)))
        if not lines or lines[0][-1] != codigo:
            raise ValueError(f"resposta inesperada do fredgraph para {codigo}")
        pairs = [(line[0], line[1]) for line in lines[1:]]
    # ausentes vêm como "." ou vazio
    return to_frame([p[0] for p in pairs], [p[1] for p in pairs], start, end)
