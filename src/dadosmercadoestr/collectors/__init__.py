"""Um módulo por fonte, todos com fetch(codigo, start, end) -> DataFrame[date, value]."""

from importlib import import_module


def get_collector(fonte: str):
    return import_module(f"{__name__}.{fonte}").fetch
