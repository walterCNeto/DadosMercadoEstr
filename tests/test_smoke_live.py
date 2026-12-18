"""Baixa 12 meses de cada série do catálogo nas fontes reais.

    pytest -m live -s

Séries `pendente` e `historico` (sem fonte ativa) não são exigidas; são listadas.
Derivadas não têm fonte própria.
"""

from datetime import date, timedelta

import pytest
from dotenv import load_dotenv

from dadosmercadoestr import catalog, config
from dadosmercadoestr.collectors import get_collector
from dadosmercadoestr.log import redact

pytestmark = pytest.mark.live


def test_every_series_returns_data():
    load_dotenv(config.root() / ".env")
    indicators = catalog.load()
    assert indicators, "catálogo vazio"
    today = date.today()
    failures, lines = [], []
    for ind in indicators:
        if ind.derivada:
            continue
        if ind.status in ("pendente", "historico"):
            lines.append(f"PENDENTE {ind.id:28} {ind.fonte}:{ind.codigo}")
            continue
        ref = f"{ind.id:28} {ind.fonte}:{ind.codigo}"
        try:
            df = get_collector(ind.fonte)(ind.codigo, today - timedelta(days=365), today)
            if df.empty:
                raise ValueError("sem dados")
            lines.append(
                f"OK       {ref}  n={len(df)} último={df['date'].iloc[-1]:%Y-%m-%d} "
                f"valor={df['value'].iloc[-1]:.3f}"
            )
        except Exception as exc:
            failures.append(f"{ref}  {redact(f'{type(exc).__name__}: {exc}')[:200]}")
            lines.append(f"FALHOU   {ref}")
    print("\n" + "\n".join(lines))
    assert not failures, "códigos sem retorno:\n" + "\n".join(failures)
