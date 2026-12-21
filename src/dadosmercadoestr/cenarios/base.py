"""Cenário base: Focus, equações satélite, valor constante e identidades."""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from .. import derived
from . import dados, satelites

ANOS = (2027, 2028, 2029)
INICIO_AMOSTRA = 2000
# id -> (prefixo Focus, escala para a unidade do catálogo): mediana usada direto
FOCUS = {
    "ipca": ("focus_ipca", 1),
    "pib_real_aa": ("focus_pib", 1),
    "selic_meta": ("focus_selic", 1),
    "ptax": ("focus_cambio", 1),
    "primario_pib_sup": ("focus_primario", 1),  # Focus: + = superávit
    "dbgg_pib": ("focus_dbgg", 1),
    "balanca_comercial": ("focus_balanca", 1e9),  # Focus em US$ bilhões
}
# preços de mercado: base = último valor; estresse = choque do episódio com trava
MERCADO = {"ibovespa", "sp500", "eurusd", "vix", "ust10", "fed_funds"}
# sem expectativa de mercado: último valor repetido
CONSTANTES = MERCADO | {"cds_5a", "embi_br"}
# trimestral anualizado, muito ruidoso: repete a média dos últimos 4 trimestres
CONSTANTES_MEDIA = {"pib_eua"}
# regressores das satélites, sempre necessários
ANCORAS = ("pib_real_aa", "selic_meta", "ipca", "ptax")
PIB_NOMINAL = "pib_nominal_12m"
RS_SUP = "primario_rs_sup"
PIB_PCT_SUP = "primario_pib_sup"
DBGG = "dbgg_pib"
DESEMPREGO = satelites.DESEMPREGO


@dataclass
class Base:
    valores: pd.DataFrame  # id × ano
    origem: dict
    nota: dict
    satelites: pd.DataFrame
    data_focus: pd.Timestamp
    corrente: pd.Series  # estimativa do ano anterior ao horizonte
    pib_nominal: pd.Series | None = None  # R$ milhões, anos corrente e do horizonte
    macro_q: pd.DataFrame | None = None  # regressores macro trimestrais da base
    series: dict | None = None  # séries do store (para refazer o macro no estresse)
    eqs: dict = field(default_factory=dict)  # id -> {"tipo": diff|log, "eq": equação, "ind": Indicator}
    spread_divida: float = np.nan  # s: juro implícito da DBGG = Selic média − s (p.p.)


def forma_choque(ind, serie: pd.Series) -> str:
    """`diff` para taxas, pp, spreads e séries que cruzam zero; `log` para níveis."""
    if ind.unidade.startswith("%") or ind.unidade == "pontos-base":
        return "diff"
    if ind.agregacao_anual == "soma" or (serie <= 0).any():
        return "diff"
    return "log"


def ids_necessarios(catalogo) -> list[str]:
    ids = [i.id for i in catalogo if i.icaap]
    for i in catalogo:
        if i.icaap and i.derivada:
            ids += derived.refs(i.derivada)
    focus = [f"{p}_a{h}" for p, _ in FOCUS.values() for h in range(4)]
    extra = [PIB_NOMINAL] if RS_SUP in ids else []
    return list(dict.fromkeys([*ids, *ANCORAS, *focus, *extra]))


def focus(series: dict, prefixo: str, anos) -> tuple[pd.Series, pd.Timestamp]:
    """Mediana da última pesquisa; `_aN` se refere a ano(pesquisa) + N."""
    data = series[f"{prefixo}_a0"].index[-1]
    saida = {}
    for ano in anos:
        h = ano - data.year
        s = series.get(f"{prefixo}_a{h}")
        if s is None or s.empty or s.index[-1].year != data.year:
            raise ValueError(f"Focus {prefixo} sem horizonte para {ano} (pesquisa {data:%Y-%m-%d})")
        saida[ano] = float(s.iloc[-1])
        data = max(data, s.index[-1])
    return pd.Series(saida), data


def _interpola(conhecido: pd.Series, alvos: pd.Series, qs, geometrica: bool) -> pd.Series:
    """Fim de trimestre entre o último valor conhecido e os alvos de fim de ano."""
    ordinal = lambda q: q.year * 4 + q.quarter  # noqa: E731
    ultimo = conhecido.dropna().index[-1]
    pontos = {ordinal(ultimo): conhecido[ultimo]}
    pontos.update({a * 4 + 4: v for a, v in alvos.items() if a * 4 + 4 > ordinal(ultimo)})
    xs = np.array(sorted(pontos))
    ys = np.array([pontos[x] for x in xs], float)
    ys = np.log(ys) if geometrica else ys
    v = np.interp([ordinal(q) for q in qs], xs, ys)
    return pd.Series(np.exp(v) if geometrica else v, index=qs)


def _repartir(conhecidos: pd.Series, alvo: float, composta: bool) -> pd.Series:
    """Trimestres desconhecidos do ano, iguais, de modo que o ano feche no `alvo`.

    `composta`: IPCA do ano = produto dos trimestres; senão, média (PIB a/a).
    """
    n = int(conhecidos.isna().sum())
    k = conhecidos.dropna().to_numpy(float)
    if composta:
        resto = (1 + alvo / 100) / np.prod(1 + k / 100)
        fill = (resto ** (1 / n) - 1) * 100
    else:
        fill = (4 * alvo - k.sum()) / n
    return conhecidos.fillna(fill)


def macro_trimestral(series: dict, caminhos: dict, corrente: int, anos) -> pd.DataFrame:
    """Regressores macro trimestrais: realizado até o 3º tri do ano corrente, depois Focus.

    Fim de ano da Selic e do câmbio = Focus, interpolados (linear e geométrica) entre
    trimestres; PIB a/a e IPCA do ano repartidos em trimestres iguais, de modo que a
    média (PIB) e o acumulado (IPCA) anuais coincidam com o Focus.
    """
    ultimo = anos[-1]
    cut = pd.Period(f"{corrente}Q4")
    qs = pd.period_range(f"{INICIO_AMOSTRA}Q1", f"{ultimo}Q4", freq="Q")
    ini = INICIO_AMOSTRA

    def real(key, como, freq):
        q = dados.trimestral(series[key], como, freq, ini, ultimo)
        q[q.index >= cut] = np.nan
        return q

    pib, ipca = real("pib_real_aa", "media", "Q"), real("ipca", "composta", "M")
    selic, ptax = real("selic_meta", "fim", "D"), real("ptax", "fim", "D")
    futuros = pd.period_range(selic.index[selic.index < cut].max() + 1, qs[-1], freq="Q")
    for key, serie in (("selic_meta", selic), ("ptax", ptax)):
        alvos = caminhos[key].loc[corrente:]
        serie.loc[futuros] = _interpola(serie, alvos, futuros, key == "ptax")
    for key, serie, comp in (("pib_real_aa", pib, False), ("ipca", ipca, True)):
        for ano in range(corrente, ultimo + 1):
            idx = [q for q in qs if q.year == ano]
            serie.loc[idx] = _repartir(serie.loc[idx], caminhos[key][ano], comp)
    cambio = 100 * np.log(ptax).diff()
    return pd.DataFrame({"pib": pib, "selic": selic, "ipca": ipca, "cambio": cambio})


def pib_nominal(s: pd.Series, pib: pd.Series, ipca: pd.Series, corrente: int, anos) -> pd.Series:
    """PIB nominal (R$ milhões) de fim de `corrente` e dos anos do horizonte.

    Âncora: PIB 12 meses mais recente do SGS, levado até dezembro do ano corrente
    pelo crescimento nominal esperado (PIB real × (1+IPCA), Focus) rateado por mês;
    depois, ano a ano, PIB real × (1+IPCA).
    """
    s = s.dropna()
    ultimo = s.index[-1]
    meses = (corrente * 12 + 11) - (ultimo.year * 12 + ultimo.month - 1)
    nivel0 = float(s.iloc[-1]) * ((1 + pib[corrente] / 100) * (1 + ipca[corrente] / 100)) ** (meses / 12)
    cadeia = encadear(nivel0, [pib[a] for a in anos], [ipca[a] for a in anos])
    return pd.Series([nivel0, *cadeia], index=[corrente, *anos])


def encadear(nivel0: float, pib, ipca) -> np.ndarray:
    """PIB nominal ano a ano: nível anterior × (1 + PIB real) × (1 + IPCA)."""
    cresc = (1 + np.asarray(pib, float) / 100) * (1 + np.asarray(ipca, float) / 100)
    return nivel0 * np.cumprod(cresc)


def _satelite(ind, s, macro_q, tipo, anos, corrente, eq=None, nivel=None):
    """(caminho anual de `corrente` e `anos`, equação, nota, trimestral) ou (None, None, nota, None).

    Sem `eq`, estima (respeitando `ind.sinais_esperados`); com `eq` (estresse), reprojeta a mesma
    equação sobre outro `macro_q`. `trimestral`: realizado até o último trimestre + projeção.
    `nivel`: a série trimestral realizada, se já calculada (não muda entre base e estresses).
    """
    como = ind.agregacao_anual
    if nivel is None:
        nivel = dados.trimestral(s, como, ind.frequencia, INICIO_AMOSTRA, anos[-1])
    log = tipo == "log"
    dep = 100 * np.log(nivel).diff() if log else nivel
    eq = eq or satelites.estimar(dep, macro_q, ind.sinais_esperados)
    if eq is None:
        return None, None, "sem equação satélite: amostra insuficiente ou todas violam o sinal esperado", None
    ultimo_q = nivel.dropna().index[-1]
    desde, ate = ultimo_q + 1, pd.Period(f"{anos[-1]}Q4")
    proj = satelites.projetar(eq, macro_q, float(dep[ultimo_q]), ate, desde)
    if log:
        proj = nivel[ultimo_q] * np.exp(proj.cumsum() / 100)
    completo = pd.concat([nivel.loc[:ultimo_q], proj])
    anual = dados.anualizar(completo, como)
    caminho = anual.loc[[corrente, *anos]]
    nota = (
        f"satélite trimestral em {' + '.join(eq['regressores'])} (R² {eq['r2']:.2f}, "
        f"n={eq['n']}); projetado de {desde} a {ate}, anualizado por {como}"
    )
    if ind.sinais_esperados:
        nota += f"; sinais esperados respeitados ({eq.get('descartadas', 0)} equações descartadas)"
    return caminho, eq, nota, completo


def construir(catalogo, series: dict, anos=ANOS) -> Base:
    by_id = {i.id: i for i in catalogo}
    icaap = [i for i in catalogo if i.icaap]
    sem_agg = [i.id for i in icaap if not i.agregacao_anual]
    if sem_agg:
        raise ValueError(f"indicadores sem agregacao_anual no catálogo: {sem_agg}")

    corrente = anos[0] - 1
    anos_ext = [corrente, *anos]

    caminhos, origem, nota, datas = {}, {}, {}, []
    for key, (prefixo, escala) in FOCUS.items():
        if key not in by_id or (key not in ANCORAS and not by_id[key].icaap):
            continue
        caminhos[key], data = focus(series, prefixo, anos_ext)
        caminhos[key] = caminhos[key] * escala
        datas.append(data)
        origem[key], nota[key] = "focus", f"mediana Focus de {data:%Y-%m-%d}, sem reagregação"
    for key in ANCORAS:
        if key not in caminhos:
            caminhos[key], data = focus(series, FOCUS[key][0], anos_ext)
            datas.append(data)
    macro_q = macro_trimestral(series, caminhos, corrente, anos)

    equacoes, eqs = [], {}
    # 2º estágio (inadimplência) usa o desemprego projetado: estima o desemprego antes
    segundo = lambda i: DESEMPREGO in i.sinais_esperados and i.id != DESEMPREGO  # noqa: E731
    for ind in sorted(icaap, key=segundo):
        key = ind.id
        if key in caminhos or ind.derivada:
            continue
        s = series[key]
        if key in CONSTANTES or key in CONSTANTES_MEDIA:
            if s.empty:
                valor, nota[key] = np.nan, "sem dados"
            elif key in CONSTANTES_MEDIA:
                valor = dados.ultimos_12m(s, "media")
                nota[key] = f"média dos 4 trimestres até {s.index[-1]:%Y-%m-%d}, constante"
            else:
                valor = float(s.iloc[-1])
                nota[key] = f"último valor ({s.index[-1]:%Y-%m-%d}), constante"
            if ind.status == "historico":
                nota[key] += "; série encerrada na fonte"
            caminhos[key] = pd.Series(valor, index=anos_ext)
            origem[key] = "constante"
            continue

        tipo = forma_choque(ind, s)
        origem[key] = "satelite"
        nivel = dados.trimestral(s, ind.agregacao_anual, ind.frequencia, INICIO_AMOSTRA, anos[-1])
        caminho, eq, nota[key], q = _satelite(ind, s, macro_q, tipo, anos, corrente, nivel=nivel)
        if eq is None:
            caminhos[key] = pd.Series(np.nan, index=anos_ext)
            continue
        caminhos[key] = caminho
        eqs[key] = {"ind": ind, "tipo": tipo, "eq": eq, "nivel": nivel}
        equacoes.append(satelites.linha(
            key, "var_log_pct" if tipo == "log" else "nivel", eq, ind.sinais_esperados))
        if key == DESEMPREGO:
            macro_q[DESEMPREGO] = q.reindex(macro_q.index)

    # média anual do câmbio: média entre os fechamentos esperados de t-1 e t
    if "ptax_media_mensal" in by_id:
        fx = pd.concat([series_anual_ptax(series, by_id, corrente - 1), caminhos["ptax"]])
        caminhos["ptax_media_mensal"] = ((fx + fx.shift(1)) / 2).loc[anos_ext]
        origem["ptax_media_mensal"] = "focus"
        nota["ptax_media_mensal"] = "média dos câmbios Focus de fim de ano t-1 e t"

    pn = None
    if RS_SUP in by_id and by_id[RS_SUP].icaap:
        pn = pib_nominal(series[PIB_NOMINAL], caminhos["pib_real_aa"], caminhos["ipca"],
                         corrente, anos)
        caminhos[RS_SUP] = caminhos[PIB_PCT_SUP] / 100 * pn
        origem[RS_SUP] = "identidade"
        nota[RS_SUP] = "% PIB (Focus) × PIB nominal projetado (PIB real × (1+IPCA), Focus)"

    pendentes = [i for i in icaap if i.derivada and i.id not in caminhos]
    while pendentes:
        prontos = [i for i in pendentes if derived.refs(i.derivada) <= set(caminhos)]
        if not prontos:
            raise ValueError(f"dependências não resolvidas: {[i.id for i in pendentes]}")
        for ind in prontos:
            frames = {
                d: pd.DataFrame(
                    {"date": pd.to_datetime([f"{a}-01-01" for a in anos_ext]),
                     "value": caminhos[d].loc[anos_ext].to_numpy()}
                )
                for d in derived.refs(ind.derivada)
            }
            out = derived.evaluate(ind.derivada, frames)
            caminhos[ind.id] = pd.Series(
                out["value"].to_numpy(), index=out["date"].dt.year
            ).reindex(anos_ext)
            origem[ind.id], nota[ind.id] = "identidade", f"identidade: {ind.derivada}"
        pendentes = [i for i in pendentes if i.id not in caminhos]

    valores = pd.DataFrame(
        [caminhos[i.id].loc[list(anos)].to_numpy() for i in icaap],
        index=[i.id for i in icaap],
        columns=list(anos),
    )
    ponte = pd.Series({i.id: caminhos[i.id].loc[corrente] for i in icaap}, dtype=float)
    cen = Base(valores, origem, nota, pd.DataFrame(equacoes), max(datas), ponte, pn,
               macro_q, series, eqs)
    cen.spread_divida = calibrar_spread_base(cen, anos)
    return cen


def series_anual_ptax(series, by_id, ano) -> pd.Series:
    """Câmbio de fim de ano realizado (para a média de `ano`+1 com o ano anterior)."""
    ind = by_id["ptax"]
    return dados.anual(series["ptax"], ind.agregacao_anual, ind.frequencia, [ano])


def macro_estresse(cen: Base, caminhos: dict, anos=ANOS) -> pd.DataFrame:
    """Regressores macro trimestrais com PIB, IPCA, Selic e câmbio estressados.

    `caminhos`: id -> valores nos `anos` (estressados); o ano corrente fica na base.
    """
    corrente = anos[0] - 1
    ext = {}
    for key in ANCORAS:
        ext[key] = pd.Series(
            [cen.corrente[key], *np.asarray(caminhos[key], float)], index=[corrente, *anos]
        )
    return macro_trimestral(cen.series, ext, corrente, anos)


def reprojetar_satelite(cen: Base, key: str, macro_q: pd.DataFrame, anos=ANOS):
    """(caminho anual em `anos`, trimestral) do satélite `key` da base, mesma equação em `macro_q`."""
    e = cen.eqs[key]
    caminho, _, _, q = _satelite(
        e["ind"], cen.series[key], macro_q, e["tipo"], anos, anos[0] - 1, eq=e["eq"],
        nivel=e.get("nivel"),
    )
    return caminho.loc[list(anos)].to_numpy(float), q


def ajustar_trimestral(q: pd.Series, alvo, como: str, anos=ANOS) -> pd.Series:
    """Desloca os trimestres de cada ano para a agregação anual de `q` fechar em `alvo`.

    Só `media` (deslocamento aditivo igual nos quatro trimestres). Ano com alvo NaN fica como está.
    """
    if como != "media":
        raise ValueError(f"ajuste trimestral só para média, não {como!r}")
    q = q.copy()
    for ano, a in zip(anos, np.asarray(alvo, float)):
        idx = q.index[q.index.year == ano]
        if not np.isnan(a):
            q.loc[idx] += a - q.loc[idx].mean()
    return q


def selic_media(macro_q: pd.DataFrame, anos=ANOS) -> np.ndarray:
    """Selic média do ano: média dos quatro fins de trimestre (% a.a.)."""
    return np.array([macro_q.loc[macro_q.index.year == a, "selic"].mean() for a in anos])


def dinamica_divida(d0: float, selic, ipca, pib, primario, spread: float = 0.0) -> np.ndarray:
    """DBGG/PIB: d_t = d_{t-1}(1+i)/((1+π)(1+g)) − primário_t (+ = superávit).

    `selic`, `ipca` (π) e `pib` (g) em % a.a.; juro implícito i = Selic − `spread` (p.p.);
    `d0` e `primario` em % do PIB.
    """
    d, saida = float(d0), []
    for s, pi, g, p in zip(*(np.asarray(x, float) for x in (selic, ipca, pib, primario))):
        d = d * (1 + (s - spread) / 100) / ((1 + pi / 100) * (1 + g / 100)) - p
        saida.append(d)
    return np.array(saida)


def calibrar_spread(d0: float, selic, ipca, pib, primario, alvo) -> float:
    """s (p.p.) que minimiza, por mínimos quadrados, (identidade − `alvo`)² na dívida.

    Juro implícito = Selic média − s. NaN se faltar algum insumo ou o alvo.
    """
    args = [np.asarray(x, float) for x in (selic, ipca, pib, primario, alvo)]
    if np.isnan(d0) or any(np.isnan(a).any() for a in args):
        return np.nan
    *ins, alvo = args

    def erro(s):
        return float(((dinamica_divida(d0, *ins, spread=s) - alvo) ** 2).sum())

    return float(minimize_scalar(erro, bounds=(-50, 50), method="bounded",
                                 options={"xatol": 1e-10}).x)


def _insumos_divida(cen: Base, anos=ANOS):
    precisa = {DBGG, "pib_real_aa", "ipca", PIB_PCT_SUP}
    if cen.macro_q is None or not precisa <= set(cen.valores.index) or DBGG not in cen.corrente:
        return None
    v = cen.valores
    return (cen.corrente[DBGG], selic_media(cen.macro_q, anos), v.loc["ipca"],
            v.loc["pib_real_aa"], v.loc[PIB_PCT_SUP])


def calibrar_spread_base(cen: Base, anos=ANOS) -> float:
    """s que faz a identidade reproduzir o Focus da DBGG nos `anos` da base."""
    ins = _insumos_divida(cen, anos)
    return np.nan if ins is None else calibrar_spread(*ins, cen.valores.loc[DBGG].to_numpy(float))


def divida_base(cen: Base, anos=ANOS) -> np.ndarray | None:
    """Identidade da dívida sobre a base (Focus + Selic trimestral, com o s calibrado);
    None se faltar insumo."""
    ins = _insumos_divida(cen, anos)
    if ins is None or np.isnan(cen.spread_divida):
        return None
    return dinamica_divida(*ins, spread=cen.spread_divida)
