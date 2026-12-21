"""Choques por episódio histórico e escolha do cenário de estresse.

Choque no ano k do episódio = valor agregado do k-ésimo bloco de 12 meses menos o
valor em t0 (início da janela), em diferença ou em log; a trava de adversidade
mantém, a cada ano, o choque mais adverso já atingido.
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


def ancora(s: pd.Series, como: str, freq: str, tipo: str, ep: Episodio) -> np.ndarray:
    """Choque acumulado no fim de cada ano do episódio, sobre o valor em t0.

    t0 = bloco de 12 meses imediatamente anterior ao início da janela (para `fim`,
    a última observação antes dela). Diferença para taxas, pp e spreads; log para
    níveis. Bloco incompleto vira NaN; sem tendência pré-episódio.
    """

    def bloco(k):
        return dados.agregar(s, como, freq, ep.inicio + pd.DateOffset(years=k))

    t0 = bloco(-1)
    durante = np.array([bloco(k) for k in range(N_ANOS)])
    if tipo == "log":
        t0 = np.log(t0) if t0 > 0 else np.nan
        durante = np.log(np.where(durante > 0, durante, np.nan))
    return durante - t0


def travar(choques: np.ndarray, adverso: str) -> np.ndarray:
    """Trava de adversidade: em cada ano, o choque mais adverso já atingido.

    Parte de 0 (t0), então nunca fica do lado favorável. Ano sem dado fica NaN.
    """
    if adverso not in ("alta", "baixa"):
        raise ValueError(f"adverso inválido: {adverso!r}")
    pior, saida = 0.0, []
    for c in np.asarray(choques, float):
        if np.isnan(c):
            saida.append(np.nan)
            continue
        pior = max(pior, c) if adverso == "alta" else min(pior, c)
        saida.append(pior)
    return np.array(saida)


def choque(s, como, freq, tipo, ep, adverso: str | None = None, trava: bool = True):
    """Choque acumulado dos 3 anos; com `trava` (e `adverso`), o mais adverso até o ano."""
    ch = ancora(s, como, freq, tipo, ep)
    return travar(ch, adverso) if trava and adverso else ch


def aplicar(base: np.ndarray, choques: np.ndarray, tipo: str, severidade: float = 1.0):
    base, choques = np.asarray(base, float), severidade * np.asarray(choques, float)
    return base * np.exp(choques) if tipo == "log" else base + choques


def choque_cds(embi_pb) -> np.ndarray:
    """CDS (em %) recebe o choque do EMBI do episódio (p.b.) dividido por 100."""
    return np.asarray(embi_pb, float) / 100


def pib_acumulado(caminho: np.ndarray) -> float:
    """Variação acumulada em %; NaN se faltar algum ano."""
    return float((np.prod(1 + np.asarray(caminho, float) / 100) - 1) * 100)


def avaliar_ancora(
    pib: pd.Series, base_pib, episodios, severidade: float = 1.0, adverso: str = "baixa",
    trava: bool = True,
) -> pd.DataFrame:
    """PIB acumulado em 3 anos, sobre a base, para cada episódio."""
    linhas = []
    for ep in episodios:
        ch = choque(pib, "media", "Q", "diff", ep, adverso, trava)
        linhas.append(
            {
                "episodio": ep.id,
                "pib_acum_estresse": pib_acumulado(aplicar(base_pib, ch, "diff", severidade)),
                "choque_acum_pp": float(np.sum(severidade * ch)),
            }
        )
    return pd.DataFrame(linhas).set_index("episodio")


def pior_episodio(avaliacao: pd.DataFrame) -> str:
    """Menor PIB acumulado; episódios sem PIB completo ficam de fora."""
    validos = avaliacao["pib_acum_estresse"].dropna()
    if validos.empty:
        raise ValueError("nenhum episódio com PIB completo")
    return validos.idxmin()
