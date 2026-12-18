"""Choques por episódio histórico e escolha do cenário de estresse.

Choque no ano k do episódio = valor agregado do k-ésimo bloco de 12 meses menos
a média dos 3 blocos anteriores ao episódio (em log para séries de nível).
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import config
from . import dados

N_ANOS = 3
ANCORA = "pib_real_aa"


@dataclass(frozen=True)
class Episodio:
    id: str
    nome: str
    inicio: pd.Timestamp
    fim: pd.Timestamp  # primeiro dia do último mês


def caminho_padrao() -> Path:
    return config.root() / "cenarios" / "episodios.yaml"


def carregar_episodios(path: Path | None = None) -> list[Episodio]:
    itens = yaml.safe_load(Path(path or caminho_padrao()).read_text(encoding="utf-8"))
    out = []
    for e in itens:
        ini = pd.Timestamp(f"{e['inicio']}-01")
        fim = pd.Timestamp(f"{e['fim']}-01")
        meses = (fim.year - ini.year) * 12 + fim.month - ini.month + 1
        if meses != 12 * N_ANOS:
            raise ValueError(f"episódio {e['id']}: {meses} meses, esperado {12 * N_ANOS}")
        out.append(Episodio(e["id"], e["nome"], ini, fim))
    if len({e.id for e in out}) != len(out):
        raise ValueError("id de episódio duplicado")
    return out


def choque(s: pd.Series, como: str, freq: str, tipo: str, ep: Episodio):
    """(choques dos 3 anos, nº de blocos pré-episódio usados na tendência).

    Blocos incompletos viram NaN; a tendência usa os blocos pré disponíveis.
    """

    def bloco(k):
        return dados.agregar(s, como, freq, ep.inicio + pd.DateOffset(years=k))

    pre = np.array([bloco(k) for k in range(-N_ANOS, 0)])
    durante = np.array([bloco(k) for k in range(N_ANOS)])
    if tipo == "log":
        pre = np.log(np.where(pre > 0, pre, np.nan))
        durante = np.log(np.where(durante > 0, durante, np.nan))
    validos = pre[~np.isnan(pre)]
    if not len(validos):
        return np.full(N_ANOS, np.nan), 0
    return durante - validos.mean(), len(validos)


def aplicar(base: np.ndarray, choques: np.ndarray, tipo: str, severidade: float = 1.0):
    base, choques = np.asarray(base, float), severidade * np.asarray(choques, float)
    return base * np.exp(choques) if tipo == "log" else base + choques


def pib_acumulado(caminho: np.ndarray) -> float:
    """Variação acumulada em %; NaN se faltar algum ano."""
    return float((np.prod(1 + np.asarray(caminho, float) / 100) - 1) * 100)


def avaliar_ancora(pib: pd.Series, base_pib, episodios, severidade: float = 1.0) -> pd.DataFrame:
    """PIB acumulado em 3 anos, sobre a base, para cada episódio."""
    linhas = []
    for ep in episodios:
        ch, n_pre = choque(pib, "media", "Q", "diff", ep)
        linhas.append(
            {
                "episodio": ep.id,
                "pib_acum_estresse": pib_acumulado(aplicar(base_pib, ch, "diff", severidade)),
                "choque_acum_pp": float(np.sum(severidade * ch)),
                "anos_pre": n_pre,
            }
        )
    return pd.DataFrame(linhas).set_index("episodio")


def pior_episodio(avaliacao: pd.DataFrame) -> str:
    """Menor PIB acumulado; episódios sem PIB completo ficam de fora."""
    validos = avaliacao["pib_acum_estresse"].dropna()
    if validos.empty:
        raise ValueError("nenhum episódio com PIB completo")
    return validos.idxmin()
