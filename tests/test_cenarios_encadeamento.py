"""Driver -> satélite no estresse e identidade da dívida."""

import numpy as np
import pandas as pd
import pytest

from dadosmercadoestr.catalog import Indicator
from dadosmercadoestr.cenarios import base, estresse, saida

EP = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))


def ind(id_, fonte, freq, un, agg, adverso, tc="nivel"):
    return Indicator(id_, id_, "BRA", fonte, "1", freq, un, "nivel", True, "ok",
                     agregacao_anual=agg, adverso=adverso, tipo_choque=tc)


def sint(fim="2026-11-01", freq="MS", seed=0, base_=5.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", fim, freq=freq)
    return pd.Series(base_ + rng.normal(scale=0.3, size=len(idx)).cumsum() * 0.1, index=idx)


@pytest.fixture(scope="module")
def cenario():
    cat = [
        ind("ipca", "sgs", "M", "% a.m.", "composta", "alta", "taxa"),
        ind("pib_real_aa", "sidra", "Q", "%", "media", "baixa", "taxa"),
        ind("selic_meta", "sgs", "D", "% a.a.", "fim", "alta"),
        ind("ptax", "sgs", "D", "R$/US$", "fim", "alta"),
        ind("primario_pib_sup", "sgs", "M", "% PIB", "fim", "baixa"),
        ind("dbgg_pib", "sgs", "M", "% PIB", "fim", "alta"),
        ind("balanca_comercial", "sgs", "M", "US$", "soma", "baixa"),
        ind("desemprego", "sgs", "M", "%", "media", "alta"),
    ]
    pib_idx = pd.date_range("2000-01-01", "2026-07-01", freq="QS")
    pib = pd.Series(np.where((pib_idx >= "2010-01-01") & (pib_idx < "2013-01-01"), -3.0, 2.0),
                    index=pib_idx)
    series = {
        "ipca": sint(seed=1, base_=0.4).clip(lower=0.05), "pib_real_aa": pib,
        "selic_meta": sint(fim="2026-12-18", freq="B", seed=3, base_=10.0),
        "ptax": sint(fim="2026-12-18", freq="B", seed=4, base_=4.0),
        "primario_pib_sup": sint(seed=5, base_=0.0), "dbgg_pib": sint(seed=6, base_=70.0),
        "balanca_comercial": sint(seed=7, base_=5e9), "desemprego": sint(seed=8, base_=9.0),
    }
    focus = {
        "focus_ipca": [5.2, 4.1, 3.9, 3.5], "focus_pib": [1.7, 1.6, 1.9, 2.0],
        "focus_selic": [13.75, 12.5, 10.75, 10.0], "focus_cambio": [5.68, 5.55, 5.6, 5.61],
        "focus_primario": [-0.5, -0.2, -0.15, 0.0001], "focus_dbgg": [83.7, 88.0, 91.9, 94.1],
        "focus_balanca": [82.5, 82.5, 83.43, 88.86],
    }
    for prefixo, vals in focus.items():
        for h, v in enumerate(vals):
            series[f"{prefixo}_a{h}"] = pd.Series([v], index=pd.DatetimeIndex(["2026-12-18"]))
    return cat, series, base.construir(cat, series)


def test_dinamica_da_divida_caso_numerico():
    # 1º ano: 100·1,21/(1,1·1,0) = 110, menos primário 2 → 108
    # 2º ano: 108·1,21/(1,1·1,1) = 108, menos primário −2 (déficit) → 110
    d = base.dinamica_divida(100, [21, 21], [10, 10], [0, 10], [2, -2])
    assert d == pytest.approx([108.0, 110.0])
    # sem juros reais, sem crescimento e sem primário, a dívida não muda
    assert base.dinamica_divida(70, [5, 5], [5, 5], [0, 0], [0, 0]) == pytest.approx([70, 70])


def test_satelite_recebe_o_driver_estressado(cenario):
    cat, series, cen = cenario
    # severidade 0: mesma equação sobre o macro da base reproduz a base
    zero = saida.estressar(cat, series, cen, EP, severidade=0.0)
    assert zero.caminho["desemprego"] == pytest.approx(cen.valores.loc["desemprego"].to_numpy())
    assert zero.regra["desemprego"] == "satélite com drivers estressados"

    # equação conhecida: desemprego = 1 − 0,5·PIB (trimestral, sem defasagem)
    cen.eqs["desemprego"]["eq"] = {
        "beta": np.array([1.0, -0.5]), "regressores": ("pib",), "r2": 1.0, "n": 99,
    }
    est = saida.estressar(cat, series, cen, EP)
    pib_est, pib_base = est.caminho["pib_real_aa"], cen.valores.loc["pib_real_aa"].to_numpy()
    assert (pib_est < pib_base - 1).all()  # o driver foi de fato estressado
    assert est.caminho["desemprego"] == pytest.approx(1.0 - 0.5 * pib_est)
    assert est.regra["pib_real_aa"].startswith("driver")


def test_divida_do_estresse_usa_identidade_com_drivers_estressados(cenario):
    cat, series, cen = cenario
    est = saida.estressar(cat, series, cen, EP)
    macro = base.macro_estresse(cen, est.caminho)
    esperado = base.dinamica_divida(
        cen.corrente["dbgg_pib"], base.selic_media(macro), est.caminho["ipca"],
        est.caminho["pib_real_aa"], cen.valores.loc["primario_pib_sup"].to_numpy(),
    )
    assert est.caminho["dbgg_pib"] == pytest.approx(esperado)
    assert "primário da base" in est.regra["dbgg_pib"]
    # sem choque, a identidade do estresse coincide com a checagem da base
    zero = saida.estressar(cat, series, cen, EP, severidade=0.0)
    assert zero.caminho["dbgg_pib"] == pytest.approx(base.divida_base(cen))


def test_sem_satelite_nem_driver_fica_nan_sinalizado(cenario):
    cat, series, cen = cenario
    tabela, est = saida.montar(cat, series, cen, EP)
    t = tabela.set_index("indicador")
    for key in ("primario_pib_sup", "balanca_comercial"):
        assert np.isnan(est.caminho[key]).all()
        assert "sem satélite nem driver" in t.at[key, "sinalizacao"]
    assert t["2029_estresse"].drop(["primario_pib_sup", "balanca_comercial"]).notna().all()


def test_checagem_do_dbgg_nos_metadados(cenario):
    _, _, cen = cenario
    linhas = saida.checagem_dbgg(cen)
    assert len(linhas) == len(base.ANOS) and "diferença" in linhas[0][1]
    ident = base.divida_base(cen)
    focus = cen.valores.loc["dbgg_pib"].to_numpy()
    assert f"{ident[0] - focus[0]:+.3f}" in linhas[0][1]
