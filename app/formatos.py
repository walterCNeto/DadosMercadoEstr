"""Única fonte de formatação do app (pt-BR). Sem Streamlit nem rede: só texto.

Os campos `formato`, `escala_origem` e `bp_de_pct` vêm do catálogo. Nada aqui altera dados:
downloads e `data/export` seguem com os valores brutos.
"""

import math

CASAS_MOEDA = 1
MENOS = "\u2212"  # sinal de menos tipográfico
FORMATOS = ("moeda_brl", "moeda_usd", "pct", "cambio_brl", "cambio_4c", "pontos", "indice", "bp")
PREFIXO = {"moeda_brl": "R$ ", "moeda_usd": "US$ ", "cambio_brl": "R$ "}
SUFIXOS_MOEDA = ((1e12, "tri"), (1e9, "bi"), (1e6, "mi"), (1e3, "mil"))
MESES = ("jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez")
VERMELHO, VERDE, CINZA = "#B5483A", "#5B8C5A", "#8A8A8A"
COR_HEX = {"vermelho": VERMELHO, "verde": VERDE, "cinza": CINZA}


def _ausente(x) -> bool:
    if x is None:
        return True
    try:
        return math.isnan(x)
    except TypeError:
        return False


def num(x, casas: int = 3, sinal: bool = False) -> str:
    """1.234,567 (ponto de milhar, vírgula decimal); ausente vira “—”. Para números sem catálogo."""
    if _ausente(x):
        return "—"
    s = f"{x:{'+' if sinal else ''},.{casas}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _br(x: float, casas: int) -> str:
    """Valor absoluto em pt-BR."""
    return f"{abs(x):,.{casas}f}".replace(",", "§").replace(".", ",").replace("§", ".")


def _sinal(x: float, casas: int, com_mais: bool) -> str:
    """'−' se negativo, '+' se positivo e `com_mais`; vazio se o valor arredonda para zero."""
    if round(x, casas) == 0:
        return ""
    return MENOS if x < 0 else ("+" if com_mais else "")


def _moeda(v: float, prefixo: str, com_mais: bool = False) -> str:
    """`v` já em unidade cheia: sufixo mil/mi/bi/tri, CASAS_MOEDA casas."""
    a = abs(v)
    for i, (lim, suf) in enumerate(SUFIXOS_MOEDA):
        if a >= lim:
            # 999,96 bi arredonda para 1.000,0: sobe de unidade
            if round(a / lim, CASAS_MOEDA) >= 1000 and i > 0:
                lim, suf = SUFIXOS_MOEDA[i - 1]
            esc = a / lim
            s = _sinal(math.copysign(esc, v), CASAS_MOEDA, com_mais)
            return f"{s}{prefixo}{_br(esc, CASAS_MOEDA)} {suf}"
    return f"{_sinal(v, CASAS_MOEDA, com_mais)}{prefixo}{_br(v, CASAS_MOEDA)}"


def _bp(x: float, bp_de_pct: bool) -> float:
    return x * 100 if bp_de_pct else x


def fmt_valor(x, formato: str, escala_origem: float = 1, bp_de_pct: bool = False,
              sinal: bool = False) -> str:
    """Valor de um indicador. `sinal=True` mostra '+' nos positivos (para diferenças)."""
    if _ausente(x):
        return "—"
    if formato in ("moeda_brl", "moeda_usd"):
        return _moeda(x * escala_origem, PREFIXO[formato], sinal)
    if formato == "pct":
        return f"{_sinal(x, 2, sinal)}{_br(x, 2)}%"
    if formato == "cambio_brl":
        return f"{_sinal(x, 2, sinal)}R$ {_br(x, 2)}"
    if formato == "cambio_4c":
        return f"{_sinal(x, 4, sinal)}{_br(x, 4)}"
    if formato == "pontos":
        return f"{_sinal(x, 0, sinal)}{_br(x, 0)} pts"
    if formato == "indice":
        return f"{_sinal(x, 1, sinal)}{_br(x, 1)}"
    if formato == "bp":
        v = _bp(x, bp_de_pct)
        return f"{_sinal(v, 0, sinal)}{_br(v, 0)} p.b."
    raise ValueError(f"formato desconhecido: {formato!r}")


def fmt_diferenca(d, formato: str, escala_origem: float = 1, bp_de_pct: bool = False) -> str:
    """Diferença entre dois níveis, com sinal: pct em p.p. (+0,25 p.p.), bp em p.b., o resto na
    unidade do formato (+R$ 3,0 bi)."""
    if _ausente(d):
        return "—"
    if formato == "pct":
        return f"{_sinal(d, 2, True)}{_br(d, 2)} p.p."
    return fmt_valor(d, formato, escala_origem, bp_de_pct, sinal=True)


def fmt_variacao_pct(d) -> str:
    """Variação relativa em %, 1 casa e sinal (+0,8%)."""
    if _ausente(d):
        return "—"
    return f"{_sinal(d, 1, True)}{_br(d, 1)}%"


def variacao(novo, ref, formato: str, escala_origem: float = 1, bp_de_pct: bool = False,
             diferenca: bool = False):
    """(texto, número com o sentido da mudança) de `novo` contra `ref`.

    pct e bp: sempre diferença (p.p./p.b.). Os demais: variação % do nível; com `diferenca=True`
    (séries com zero ou negativos, em que a razão não faz sentido), diferença na unidade do formato.
    """
    if _ausente(novo) or _ausente(ref):
        return "—", None
    if formato in ("pct", "bp") or diferenca or ref == 0:
        d = novo - ref
        return fmt_diferenca(d, formato, escala_origem, bp_de_pct), d
    d = (novo / ref - 1) * 100
    return fmt_variacao_pct(d), d


def seta_cor(d, adverso: str = "") -> tuple[str, str]:
    """(seta, cor) de um movimento `d`: ▲/▼; vermelho se adverso, verde se favorável, cinza se
    neutro (`adverso` = alta | baixa | neutro; vazio = neutro) ou sem variação."""
    if d is None or _ausente(d) or d == 0:
        return "", "cinza"
    seta = "▲" if d > 0 else "▼"
    if adverso not in ("alta", "baixa"):
        return seta, "cinza"
    ruim = (d > 0) == (adverso == "alta")
    return seta, "vermelho" if ruim else "verde"


def fmt_data(d, freq: str = "D") -> str:
    """nov/26 (mensal), 3T26 (trimestral), 2026 (anual), dd/mm/aa (diária e semanal)."""
    import pandas as pd

    d = pd.Timestamp(d)
    if freq == "M":
        return f"{MESES[d.month - 1]}/{d:%y}"
    if freq == "Q":
        return f"{(d.month - 1) // 3 + 1}T{d:%y}"
    if freq == "A":
        return f"{d.year}"
    return f"{d:%d/%m/%y}"


def eixo(formato: str, escala_origem: float = 1, bp_de_pct: bool = False, valores=()):
    """(fator, kwargs de update_yaxes): plote `y * fator` com esses kwargs e os ticks saem no
    mesmo formato do restante do app (R$ 7,5 bi, 13,75%, 165.026 pts). Para moeda a unidade
    (mil/mi/bi/tri) segue a maior magnitude de `valores` (unidade da origem)."""
    if formato in ("moeda_brl", "moeda_usd"):
        vs = [abs(v) * escala_origem for v in valores if not _ausente(v)]
        topo = max(vs, default=0.0)
        lim, suf = next(((l, s) for l, s in SUFIXOS_MOEDA if topo >= l), (1.0, ""))
        return escala_origem / lim, dict(tickformat=",.2~f", tickprefix=PREFIXO[formato],
                                         ticksuffix=f" {suf}" if suf else "")
    if formato == "pct":
        return 1.0, dict(tickformat=",.2~f", ticksuffix="%")
    if formato == "cambio_brl":
        return 1.0, dict(tickformat=",.2f", tickprefix="R$ ")
    if formato == "cambio_4c":
        return 1.0, dict(tickformat=",.4f")
    if formato == "pontos":
        return 1.0, dict(tickformat=",.0f", ticksuffix=" pts")
    if formato == "indice":
        return 1.0, dict(tickformat=",.1f")
    if formato == "bp":
        return (100.0 if bp_de_pct else 1.0), dict(tickformat=",.0f", ticksuffix=" p.b.")
    raise ValueError(f"formato desconhecido: {formato!r}")
