import os
from pathlib import Path


def root() -> Path:
    """Raiz do projeto (DME_HOME sobrepõe; padrão: instalação editável)."""
    env = os.getenv("DME_HOME")
    return Path(env) if env else Path(__file__).resolve().parents[2]


def catalog_path() -> Path:
    return root() / "catalog" / "indicators.yaml"


def data_dir() -> Path:
    return root() / "data"


def db_path() -> Path:
    return data_dir() / "dme.duckdb"


def export_dir() -> Path:
    return data_dir() / "export"
