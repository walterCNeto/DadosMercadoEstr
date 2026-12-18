"""Cenário base: Focus, equações satélite, valor constante e identidades."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import derived
from . import dados, satelites

ANOS = (2027, 2028, 2029)
INICIO_AMOSTRA = 2000
FOCUS = {
    "ipca": "focus_ipca",
    "pib_real_aa": "focus_pib",
    "selic_meta": "focus_selic",
    "ptax": "focus_cambio",
}
# sem expectativa de mercado: último valor repetido
CONSTANTES = {"sp500", "vix", "ust10", "fed_funds", "eurusd", "cds_5a", "embi_br"}
# trimestral anualizado, muito ruidoso: repete a média dos últimos 4 trimestres
CONSTANTES_MEDIA = {"pib_eua"}
# regressores das satélites, sempre necessários
ANCORAS = ("pib_real_aa", "selic_meta", "ipca", "ptax")


@dataclass
class Base:
    valores: pd.DataFrame  # id × ano
    origem: dict
    nota: dict
    satelites: pd.DataFrame
    data_focus: pd.Timestamp
    corrente: pd.Series  # estimativa do ano anterior ao horizonte


def tipo_choque(ind, serie: pd.Series) -> str:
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
    focus = [f"{p}_a{h}" for p in FOCUS.values() for h in range(4)]
    return list(dict.fromkeys([*ids, *ANCORAS, *focus]))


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


def construir(catalogo, series: dict, anos=ANOS) -> Base:
    by_id = {i.id: i for i in catalogo}
    icaap = [i for i in catalogo if i.icaap]
    sem_agg = [i.id for i in icaap if not i.agregacao_anual]
    if sem_agg:
        raise ValueError(f"indicadores sem agregacao_anual no catálogo: {sem_agg}")

    corrente = anos[0] - 1
    anos_ext = [corrente, *anos]
    historico = range(INICIO_AMOSTRA, corrente)  # só anos encerrados

    def hist(key):
        ind = by_id[key]
        return dados.anual(series[key], ind.agregacao_anual, ind.frequencia, historico)

    caminhos, origem, nota, datas = {}, {}, {}, []
    for key, prefixo in FOCUS.items():
        caminhos[key], data = focus(series, prefixo, anos_ext)
        datas.append(data)
        origem[key], nota[key] = "focus", f"mediana Focus de {data:%Y-%m-%d}"

    def macro(anuais: dict) -> pd.DataFrame:
        cambio = 100 * np.log(anuais["ptax"]).diff()
        return pd.DataFrame(
            {"pib": anuais["pib_real_aa"], "selic": anuais["selic_meta"],
             "ipca": anuais["ipca"], "cambio": cambio}
        )

    macro_hist = macro({k: hist(k) for k in ANCORAS})
    # o câmbio do ano corrente precisa do ano anterior para a variação
    futuro = {
        k: pd.concat([hist(k).loc[[corrente - 1]], caminhos[k]]) for k in ANCORAS
    }
    macro_fut = macro(futuro)

    equacoes = []
    for ind in icaap:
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

        log = tipo_choque(ind, s) == "log"
        y = hist(key)
        atual = dados.ultimos_12m(s, ind.agregacao_anual)
        anterior = y.get(corrente - 1, np.nan)
        dep = 100 * np.log(y).diff() if log else y
        ultimo = 100 * np.log(atual / anterior) if log else atual
        eq = satelites.estimar(dep, macro_hist)
        origem[key] = "satelite"
        if eq is None:
            caminhos[key] = pd.Series(np.nan, index=anos_ext)
            nota[key] = "amostra insuficiente para a equação satélite"
            continue
        proj = satelites.projetar(eq, macro_fut, ultimo, anos)
        if log:
            proj = atual * np.exp(proj.cumsum() / 100)
        caminhos[key] = pd.concat([pd.Series({corrente: atual}), proj])
        nota[key] = (
            f"satélite em {' + '.join(eq['regressores'])} (R² {eq['r2']:.2f}); "
            f"{corrente} = ano móvel até {s.index[-1]:%Y-%m-%d}"
        )
        equacoes.append(satelites.linha(key, "var_log_pct" if log else "nivel", eq))

    # média anual do câmbio: média entre os fechamentos esperados de t-1 e t
    if "ptax_media_mensal" in by_id:
        fx = futuro["ptax"]
        caminhos["ptax_media_mensal"] = ((fx + fx.shift(1)) / 2).loc[anos_ext]
        origem["ptax_media_mensal"] = "focus"
        nota["ptax_media_mensal"] = "média dos câmbios Focus de fim de ano t-1 e t"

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
    return Base(valores, origem, nota, pd.DataFrame(equacoes), max(datas), ponte)
