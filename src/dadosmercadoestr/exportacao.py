"""Exportações para o app (`data/export`): cenários, run_log e qualidade.

Regra dos parquets de séries: só grava se o conteúdo mudou (os bytes variam entre
máquinas e gerariam commits sem mudança de dados). `gerado_em` é ignorado na comparação.
"""

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import quality
from .cenarios import base, saida

CENARIOS = "cenarios_latest.parquet"
METADADOS = "metadados_latest.json"
EPISODIOS = "episodios_latest.parquet"
RUN_LOG = "run_log_latest.parquet"
QUALIDADE = "quality_latest.parquet"


def gravar_parquet_se_mudou(df: pd.DataFrame, path: Path) -> bool:
    """Grava `df` em `path` se o conteúdo mudou. True se gravou."""
    df = df.reset_index(drop=True)
    if path.exists():
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(path), df, check_dtype=False)
            return False
        except (AssertionError, ValueError, OSError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return True


def _json_seguro(v):
    if isinstance(v, dict):
        return {str(k): _json_seguro(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_seguro(x) for x in v]
    if isinstance(v, (np.floating, float)):
        return None if math.isnan(v) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if v is None or isinstance(v, (str, int)):
        return v
    return str(v)


def _sem_volatil(obj: dict) -> dict:
    """Metadados sem o que muda a cada geração (data de geração)."""
    obj = {k: v for k, v in obj.items() if k != "gerado_em"}
    obj["campos"] = [c for c in obj.get("campos", []) if c.get("campo") != "gerado em"]
    return obj


def gravar_json_se_mudou(obj: dict, path: Path) -> bool:
    obj = _json_seguro(obj)
    if path.exists():
        try:
            if _sem_volatil(json.loads(path.read_text(encoding="utf-8"))) == _sem_volatil(obj):
                return False
        except (ValueError, OSError):
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return True


def metadados_json(res: saida.Resultado) -> dict:
    ep = res.episodio
    return {
        "gerado_em": pd.Timestamp.today().strftime("%Y-%m-%d"),
        "anos": list(base.ANOS),
        "episodio": {"id": ep.id, "nome": ep.nome, "inicio": f"{ep.inicio:%Y-%m}",
                     "fim": f"{ep.fim:%Y-%m}"},
        "severidade": res.severidade,
        "trava": res.trava,
        "data_focus": f"{res.data_focus:%Y-%m-%d}",
        "vintage": None if res.vintage is None else str(res.vintage),
        "spread_divida": res.spread_divida,
        "justificativa": res.justificativa,
        "por_replay": [{"indicador": k, "r2": r} for k, r in res.estresse.por_replay],
        "campos": res.metadados.to_dict("records"),
        "satelites": saida.resumo_satelites(res.equacoes).to_dict("records"),
    }


def exportar_cenarios(res: saida.Resultado, pasta: Path) -> dict[str, bool]:
    """cenarios_latest.parquet, metadados_latest.json e episodios_latest.parquet em `pasta`.

    Devolve {arquivo: gravou?}.
    """
    return {
        CENARIOS: gravar_parquet_se_mudou(res.tabela, pasta / CENARIOS),
        METADADOS: gravar_json_se_mudou(metadados_json(res), pasta / METADADOS),
        EPISODIOS: gravar_parquet_se_mudou(res.sensibilidade, pasta / EPISODIOS),
    }


def exportar_status(run_log: pd.DataFrame, qualidade: pd.DataFrame, pasta: Path) -> dict[str, bool]:
    """run_log (última rodada) e relatório de qualidade, como parquet em `pasta`."""
    saida_ = {}
    if len(run_log):
        saida_[RUN_LOG] = gravar_parquet_se_mudou(run_log, pasta / RUN_LOG)
    quali = qualidade.copy()
    quali["date"] = quali["date"].astype("string")
    quali["detail"] = quali["detail"].astype("string")
    saida_[QUALIDADE] = gravar_parquet_se_mudou(quali[quality.COLUMNS], pasta / QUALIDADE)
    return saida_
