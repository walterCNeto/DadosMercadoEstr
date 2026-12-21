"""Núcleo puro dos cenários: `gerar(dados, episodio, severidade)`.

Sem DuckDB, sem rede e sem gravar arquivos: recebe as séries já carregadas (DataFrames dos
parquets de `data/export`) e devolve o `saida.Resultado`. A CLI (`saida.gerar`) e o app
Streamlit usam esta mesma função.
"""

import pandas as pd

from .. import catalog
from . import base, dados as dados_, estresse, saida


def ultima_versao(df: pd.DataFrame) -> pd.Series:
    """Série (índice = data) com a última vintage de cada data.

    `df`: colunas `date`, `value` e, opcionalmente, `vintage_ts` (parquet com vintages).
    """
    df = df[["date", "value", *(["vintage_ts"] if "vintage_ts" in df else [])]].dropna(subset=["value"])
    if "vintage_ts" in df:
        df = df.sort_values("vintage_ts")
    df = df.drop_duplicates("date", keep="last").sort_values("date")
    return pd.Series(df["value"].to_numpy(float), index=pd.DatetimeIndex(df["date"]))


def para_series(dados, ids) -> tuple[dict, object]:
    """({id: Series}, maior vintage_ts) a partir de `dados` ({id: DataFrame | Series}).

    Id ausente em `dados` vira série vazia (o núcleo acusa o que faltar de essencial).
    """
    series, vintage = {}, None
    for key in ids:
        d = dados.get(key)
        if d is None:
            series[key] = pd.Series(dtype=float, index=pd.DatetimeIndex([]))
            continue
        if isinstance(d, pd.Series):
            series[key] = d.sort_index().astype(float)
            continue
        series[key] = ultima_versao(d)
        if "vintage_ts" in d and len(d):
            ts = d["vintage_ts"].max()
            vintage = ts if vintage is None else max(vintage, ts)
    return series, vintage


def gerar(dados, episodio: str | None = None, severidade: float = 1.0, trava: bool = True,
          *, catalogo=None, episodios=None, config=None) -> saida.Resultado:
    """Tabela ICAAP base × estresse a partir de `dados` ({id: DataFrame(date, value[, vintage_ts])}).

    `episodio`: id de `cenarios/episodios.yaml`; padrão = `episodio_icaap` de `cenarios/config.yaml`.
    `catalogo`, `episodios` e `config` já carregados evitam reler os YAML.
    """
    catalogo = catalogo if catalogo is not None else catalog.load()
    series, vintage = para_series(dados, base.ids_necessarios(catalogo))
    return gerar_de_series(series, vintage, episodio, severidade, trava, catalogo=catalogo,
                           episodios=episodios, config=config)


def gerar_de_series(series: dict, vintage, episodio=None, severidade=1.0, trava=True, *,
                    catalogo=None, episodios=None, config=None) -> saida.Resultado:
    catalogo = catalogo if catalogo is not None else catalog.load()
    por_id = {i.id: i for i in catalogo}
    cen = base.construir(catalogo, series)

    cfg = config if config is not None else estresse.carregar_config()
    episodios = episodios if episodios is not None else estresse.carregar_episodios()
    padrao = cfg["episodio_icaap"]
    escolhido = episodio or padrao
    por_ep = {e.id: e for e in episodios}
    if escolhido not in por_ep:
        raise ValueError(f"episódio desconhecido: {escolhido} (opções: {', '.join(por_ep)})")
    ep = por_ep[escolhido]
    if escolhido == padrao:
        origem = "cenarios/config.yaml: episodio_icaap"
        justificativa = str(cfg.get("justificativa", "")).strip()
    else:
        origem = "informado explicitamente (sobrepõe cenarios/config.yaml)"
        justificativa = "episódio informado pelo usuário; ver justificativa do config.yaml para o padrão"

    estresses = {e.id: saida.estressar(catalogo, series, cen, e, severidade, trava) for e in episodios}
    tabela = saida.tabela_icaap(catalogo, series, cen, estresses[ep.id])
    sensib = saida.sensibilidade(cen, estresses, episodios, ep.id)

    corrente = base.ANOS[0] - 1
    historico = pd.DataFrame(
        {
            key: dados_.anual(series[key], por_id[key].agregacao_anual,
                              por_id[key].frequencia, range(2019, corrente))
            for key, _ in saida.FIGURA
        }
    ).T
    historico[corrente] = cen.corrente.loc[historico.index]

    meta = saida._metadados(cen, vintage, ep, severidade, origem, justificativa, trava,
                            estresses[ep.id])
    return saida.Resultado(
        tabela, ep, sensib, [], cen.satelites, justificativa, cen.spread_divida,
        estresses[ep.id], meta, historico, estresses, cen.data_focus, vintage, severidade, trava,
    )
