"""Leitura e validação de catalog/indicators.yaml."""

from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from . import config

BLOCOS = {"BRA", "EXT"}
FONTES = {"sgs", "sidra", "focus", "ipeadata", "fred", "yfinance", "comexstat"}
FREQUENCIAS = {"D", "W", "M", "Q", "A"}
STATUS = {"ok", "proxy", "pendente"}


@dataclass(frozen=True)
class Indicator:
    id: str
    nome: str
    bloco: str
    fonte: str
    codigo: str
    frequencia: str
    unidade: str
    transformacao: str
    icaap: bool
    status: str
    nota: str = ""


def _expand(raw: dict) -> list[dict]:
    """`horizontes: [0,1]` gera um indicador por horizonte (id_a0, id_a1...)."""
    horizons = raw.pop("horizontes", None)
    if horizons is None:
        return [raw]
    return [
        {
            **raw,
            "id": f"{raw.get('id')}_a{h}",
            "nome": f"{raw.get('nome')} (ano corrente+{h})",
            "codigo": str(raw.get("codigo", "")).replace("{h}", str(h)),
        }
        for h in horizons
    ]


def load_raw(path: Path | None = None) -> list[dict]:
    text = Path(path or config.catalog_path()).read_text(encoding="utf-8")
    items = yaml.safe_load(text) or []
    return [entry for item in items for entry in _expand(dict(item))]


def validate(entries: list[dict]) -> list[str]:
    errors: list[str] = []
    known = [f.name for f in fields(Indicator)]
    seen: set[str] = set()
    for i, e in enumerate(entries):
        ref = e.get("id") or f"#{i}"
        missing = [k for k in known if k != "nota" and k not in e]
        if missing:
            errors.append(f"{ref}: campos ausentes {missing}")
            continue
        extra = sorted(set(e) - set(known))
        if extra:
            errors.append(f"{ref}: campos desconhecidos {extra}")
        if ref in seen:
            errors.append(f"{ref}: id duplicado")
        seen.add(ref)
        for key, allowed in (
            ("bloco", BLOCOS),
            ("fonte", FONTES),
            ("frequencia", FREQUENCIAS),
            ("status", STATUS),
        ):
            if e[key] not in allowed:
                errors.append(f"{ref}: {key}={e[key]!r} inválido {sorted(allowed)}")
        if not isinstance(e["icaap"], bool):
            errors.append(f"{ref}: icaap deve ser booleano")
        if not str(e["codigo"] or "") and e["status"] != "pendente":
            errors.append(f"{ref}: codigo vazio com status {e['status']}")
        if e["status"] != "ok" and not e.get("nota"):
            errors.append(f"{ref}: status {e['status']} exige nota")
    return errors


def load(path: Path | None = None) -> list[Indicator]:
    entries = load_raw(path)
    errors = validate(entries)
    if errors:
        raise ValueError("catálogo inválido:\n" + "\n".join(errors))
    return [Indicator(**{**e, "codigo": str(e["codigo"] or "")}) for e in entries]
