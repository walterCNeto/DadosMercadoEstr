"""Choques por episódio histórico e escolha do cenário de estresse.

Choque no ano k do episódio = valor agregado do k-ésimo bloco de 12 meses menos o
valor em t0 (início da janela), em diferença ou em log. Trava de adversidade, por
`tipo_choque` do catálogo: `nivel` mantém o choque mais adverso já atingido (máximo
acumulado); `taxa` zera, ano a ano, o choque no sentido favorável, sem carregá-lo.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .. import config
from . import dados

N_ANOS = 3
TIPOS_CHOQUE = ("nivel", "taxa")
# recebem o choque do episódio; todo indicador com satélite é projetado sobre eles
DRIVERS = (
    "pib_real_aa", "ipca", "selic_meta", "ptax", "embi_br", "cds_5a", "ibovespa",
    "sp500", "vix", "ust10", "fed_funds", "eurusd", "pib_eua", "crb",
    "primario_pib_sup", "balanca_comercial",
)
# satélites com estresse = mais adverso entre o satélite e a base + Δ realizado no episódio
# (igpm: o satélite tem Selic com sinal negativo e o estresse cairia abaixo da base em 2029)
PISO_CONSERVADOR = ("inad_pf_livres", "inad_pj_livres", "inad_total_livres", "desemprego", "igpm")
# satélite com R² abaixo disso não é confiável sob estresse: replay do episódio (só a base usa o satélite)
R2_MINIMO = 0.30


@dataclass(frozen=True)
class Episodio:
    id: str
    nome: str
    inicio: pd.Timestamp
    fim: pd.Timestamp  # primeiro dia do último mês


def caminho_padrao() -> Path:
    return config.root() / "cenarios" / "episodios.yaml"


def carregar_config(path: Path | None = None) -> dict:
    """cenarios/config.yaml: `episodio_icaap` e `justificativa`."""
    path = Path(path or config.root() / "cenarios" / "config.yaml")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not cfg.get("episodio_icaap"):
        raise ValueError(f"{path}: `episodio_icaap` ausente")
    return cfg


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


def travar_ano(choques: np.ndarray, adverso: str) -> np.ndarray:
    """Trava ano a ano (séries em taxa): choque favorável vira 0; o adverso é mantido.

    Não carrega o pior valor para os anos seguintes. Ano sem dado fica NaN.
    """
    if adverso not in ("alta", "baixa"):
        raise ValueError(f"adverso inválido: {adverso!r}")
    c = np.asarray(choques, float)
    corte = np.fmax if adverso == "alta" else np.fmin
    return np.where(np.isnan(c), np.nan, corte(c, 0.0))


def choque(s, como, freq, tipo, ep, adverso: str | None = None, trava: bool = True,
           tipo_choque: str = "nivel"):
    """Choque dos 3 anos sobre t0 (`tipo`: diff|log); com `trava` (e `adverso`), por `tipo_choque`."""
    if tipo_choque not in TIPOS_CHOQUE:
        raise ValueError(f"tipo_choque inválido: {tipo_choque!r}")
    ch = ancora(s, como, freq, tipo, ep)
    if not (trava and adverso in ("alta", "baixa")):  # `neutro`: sem sentido adverso, sem trava
        return ch
    return travar(ch, adverso) if tipo_choque == "nivel" else travar_ano(ch, adverso)


def mais_adverso(adverso: str, *caminhos) -> np.ndarray:
    """Ano a ano, o valor mais adverso entre os caminhos (NaN só se todos forem NaN)."""
    if adverso not in ("alta", "baixa"):
        raise ValueError(f"adverso inválido: {adverso!r}")
    m = np.vstack([np.asarray(c, float) for c in caminhos])
    return np.fmax.reduce(m) if adverso == "alta" else np.fmin.reduce(m)


def aplicar(base: np.ndarray, choques: np.ndarray, tipo: str, severidade: float = 1.0):
    base, choques = np.asarray(base, float), severidade * np.asarray(choques, float)
    return base * np.exp(choques) if tipo == "log" else base + choques


def choque_cds(embi_pb) -> np.ndarray:
    """CDS (em %) recebe o choque do EMBI do episódio (p.b.) dividido por 100."""
    return np.asarray(embi_pb, float) / 100


def pib_acumulado(caminho: np.ndarray) -> float:
    """Variação acumulada em %; NaN se faltar algum ano."""
    return float((np.prod(1 + np.asarray(caminho, float) / 100) - 1) * 100)
