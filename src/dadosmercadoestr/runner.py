"""Orquestra a atualização: falha de uma série não derruba o batch."""

import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

from . import derived
from .collectors import get_collector
from .log import event, redact


@dataclass
class Result:
    ok: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    rows: int = 0


HISTORY_START = date(1900, 1, 1)


def _fetch(ind, store, export_dir, start, today) -> int:
    restored = store.restore(ind.id, export_dir)
    if start:
        since = start
    elif ind.status == "historico":  # série encerrada: sempre a história toda
        since = HISTORY_START
    else:
        since = store.start_for(ind.id, ind.frequencia)
    first_load = store.last_date(ind.id) is None
    df = get_collector(ind.fonte)(ind.codigo, since, today)
    if df.empty:
        if first_load:
            raise ValueError("fonte não retornou dados")
        event("empty", logging.WARNING, id=ind.id, start=since)
        return -1
    n = store.upsert(ind.id, df, ind.fonte)
    event(
        "updated",
        id=ind.id,
        fonte=ind.fonte,
        start=since,
        fetched=len(df),
        new=n,
        restored=restored,
    )
    return n


def _derive(ind, store, export_dir, today) -> int:
    restored = store.restore(ind.id, export_dir)
    frames = {}
    for dep in sorted(derived.refs(ind.derivada)):
        store.restore(dep, export_dir)
        frames[dep] = store.latest(dep)
        if frames[dep].empty:
            raise ValueError(f"dependência sem dados: {dep}")
    df = derived.evaluate(ind.derivada, frames, today)
    if df.empty:
        raise ValueError("expressão não gerou dados")
    n = store.upsert(ind.id, df, "derivada")
    event("derived", id=ind.id, rows=len(df), new=n, restored=restored)
    return n


def update(
    indicators, store, export_dir: Path, start: date | None = None, catalog=None
) -> Result:
    """Baixa as séries e depois recalcula as derivadas que dependem delas.

    `catalog` é o catálogo completo (padrão: os próprios `indicators`).
    """
    result = Result()
    today = date.today()
    run_ts = datetime.now(timezone.utc).replace(tzinfo=None)
    sources = [i for i in indicators if not i.derivada]
    for ind in sources + derived.plan(indicators, catalog or indicators):
        began = time.perf_counter()
        status, n, error = "ok", 0, None
        if not ind.codigo and not ind.derivada:
            event("skip", id=ind.id, reason="sem codigo")
            status = "skip"
        else:
            try:
                if ind.derivada:
                    n = _derive(ind, store, export_dir, today)
                else:
                    n = _fetch(ind, store, export_dir, start, today)
                if n < 0:
                    status, n = "vazio", 0
                result.ok.append(ind.id)
                result.rows += n
            except Exception as exc:  # isolamento por série é intencional
                status = "falha"
                error = redact(f"{type(exc).__name__}: {exc}")[:500]
                result.failed[ind.id] = error
                event("failed", logging.ERROR, id=ind.id, fonte=ind.fonte, error=error)
        store.log_run(run_ts, ind.id, status, n, error, time.perf_counter() - began)
    return result
