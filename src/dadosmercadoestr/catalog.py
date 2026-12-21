"""Leitura e validação de catalog/indicators.yaml."""

from dataclasses import dataclass, field, fields
from pathlib import Path

import yaml

from . import config, derived

BLOCOS = {"BRA", "EXT"}
FONTES = {"sgs", "sidra", "focus", "ipeadata", "fred", "yfinance", "comexstat", "derivada"}
FREQUENCIAS = {"D", "W", "M", "Q", "A"}
STATUS = {"ok", "proxy", "pendente", "historico"}
AGREGACOES = {"fim", "media", "soma", "composta"}
ADVERSOS = {"alta", "baixa", "neutro"}
REGRESSORES = {"pib", "selic", "ipca", "cambio", "desemprego"}
SINAIS = {"+", "-"}
TIPOS_CHOQUE = {"nivel", "taxa"}
FORMATOS = {"moeda_brl", "moeda_usd", "pct", "cambio_brl", "cambio_4c", "pontos", "indice", "bp"}
ESCALAS = {1.0, 1e3, 1e6, 1e9}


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
    derivada: str = ""
    agregacao_anual: str = ""
    adverso: str = ""
    tipo_choque: str = ""
    sinais_esperados: dict = field(default_factory=dict)
    formato: str = "indice"  # só exibição (app/formatos.py); obrigatório no YAML
    escala_origem: float = 1.0
    bp_de_pct: bool = False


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
        optional = {"nota", "derivada", "agregacao_anual", "adverso", "tipo_choque", "sinais_esperados",
                    "bp_de_pct"}
        if e.get("fonte") == "derivada":
            optional.add("codigo")
        optional |= {"formato", "escala_origem"}  # têm padrão no dataclass, mas o YAML os exige
        missing = [k for k in known if k not in optional and k not in e]
        missing += [k for k in ("formato", "escala_origem") if k not in e]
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
        if e["formato"] not in FORMATOS:
            errors.append(f"{ref}: formato={e['formato']!r} inválido {sorted(FORMATOS)}")
        try:
            escala_ok = float(e["escala_origem"]) in ESCALAS
        except (TypeError, ValueError):
            escala_ok = False
        if not escala_ok:
            errors.append(f"{ref}: escala_origem={e['escala_origem']!r} inválido (1, 1e3, 1e6, 1e9)")
        if "bp_de_pct" in e and (not isinstance(e["bp_de_pct"], bool) or e["formato"] != "bp"):
            errors.append(f"{ref}: bp_de_pct deve ser booleano e só vale no formato bp")
        agg = e.get("agregacao_anual")
        if agg and agg not in AGREGACOES:
            errors.append(f"{ref}: agregacao_anual={agg!r} inválido {sorted(AGREGACOES)}")
        if not isinstance(e["icaap"], bool):
            errors.append(f"{ref}: icaap deve ser booleano")
        adv = e.get("adverso")
        if adv and adv not in ADVERSOS:
            errors.append(f"{ref}: adverso={adv!r} inválido {sorted(ADVERSOS)}")
        if e["icaap"] is True and not adv:
            errors.append(f"{ref}: indicador icaap exige `adverso` (alta|baixa|neutro)")
        tc = e.get("tipo_choque")
        if tc and tc not in TIPOS_CHOQUE:
            errors.append(f"{ref}: tipo_choque={tc!r} inválido {sorted(TIPOS_CHOQUE)}")
        if e["icaap"] is True and not tc:
            errors.append(f"{ref}: indicador icaap exige `tipo_choque` (nivel|taxa)")
        sinais = e.get("sinais_esperados")
        if sinais:
            if not isinstance(sinais, dict):
                errors.append(f"{ref}: sinais_esperados deve ser um mapa regressor -> + | -")
            else:
                for r, s in sinais.items():
                    if r not in REGRESSORES or s not in SINAIS:
                        errors.append(
                            f"{ref}: sinais_esperados {r!r}: {s!r} inválido "
                            f"({sorted(REGRESSORES)} -> {sorted(SINAIS)})")
        if e["fonte"] == "derivada":
            if e.get("codigo") or not e.get("derivada"):
                errors.append(f"{ref}: derivada exige `derivada` e não aceita codigo")
        elif e.get("derivada"):
            errors.append(f"{ref}: `derivada` exige fonte derivada")
        elif not str(e["codigo"] or "") and e["status"] != "pendente":
            errors.append(f"{ref}: codigo vazio com status {e['status']}")
        if e["status"] != "ok" and not e.get("nota"):
            errors.append(f"{ref}: status {e['status']} exige nota")
    return errors + _validate_derived(entries)


def _validate_derived(entries: list[dict]) -> list[str]:
    errors: list[str] = []
    ids = {e.get("id") for e in entries}
    deps: dict[str, set[str]] = {}
    for e in entries:
        if not e.get("derivada"):
            continue
        try:
            deps[e.get("id")] = derived.refs(str(e["derivada"]))
        except ValueError as exc:
            errors.append(f"{e.get('id')}: {exc}")
    for key, names in deps.items():
        for name in sorted(names - ids):
            errors.append(f"{key}: referência desconhecida {name!r}")

    def cycles(key, path):
        return key in path or any(cycles(d, path | {key}) for d in deps.get(key, ()))

    errors += [f"{key}: dependência circular" for key in deps if cycles(key, set())]
    return errors


def load(path: Path | None = None) -> list[Indicator]:
    entries = load_raw(path)
    errors = validate(entries)
    if errors:
        raise ValueError("catálogo inválido:\n" + "\n".join(errors))
    return [Indicator(**{**e, "codigo": str(e.get("codigo") or ""), "escala_origem": float(e["escala_origem"])})
            for e in entries]
