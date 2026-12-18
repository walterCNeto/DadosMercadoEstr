"""Orquestra a atualização: falha de uma série não derruba o batch."""

import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .collectors import get_collector
from .log import event, redact


@dataclass
class Result:
    ok: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    rows: int = 0


def update(indicators, store, export_dir: Path, start: date | None = None) -> Result:
    result = Result()
    today = date.today()
    for ind in indicators:
        if not ind.codigo:
            event("skip", id=ind.id, reason="sem codigo")
            continue
        try:
            restored = store.restore(ind.id, export_dir)
            since = start or store.start_for(ind.id, ind.frequencia)
            first_load = store.last_date(ind.id) is None
            df = get_collector(ind.fonte)(ind.codigo, since, today)
            if df.empty:
                if first_load:
                    raise ValueError("fonte não retornou dados")
                event("empty", logging.WARNING, id=ind.id, start=since)
            n = store.upsert(ind.id, df, ind.fonte)
            result.ok.append(ind.id)
            result.rows += n
            event(
                "updated",
                id=ind.id,
                fonte=ind.fonte,
                start=since,
                fetched=len(df),
                new=n,
                restored=restored,
            )
        except Exception as exc:  # isolamento por série é intencional
            msg = redact(f"{type(exc).__name__}: {exc}")[:500]
            result.failed[ind.id] = msg
            event("failed", logging.ERROR, id=ind.id, fonte=ind.fonte, error=msg)
    return result
