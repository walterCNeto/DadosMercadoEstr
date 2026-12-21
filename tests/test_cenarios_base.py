import numpy as np
import pandas as pd
import pytest

from dadosmercadoestr import catalog
from dadosmercadoestr.cenarios import base, dados, satelites


def mensal(inicio, valores):
    return pd.Series(valores, index=pd.date_range(inicio, periods=len(valores), freq="MS"), dtype=float)


@pytest.mark.parametrize(
    "como,esperado",
    [("fim", 12.0), ("media", 6.5), ("soma", 78.0),
     ("composta", (np.prod(1 + np.arange(1, 13) / 100) - 1) * 100)],
)
def test_agregacao_anual(como, esperado):
    s = mensal("2025-01-01", range(1, 13))
    assert dados.anual(s, como, "M", [2025])[2025] == pytest.approx(esperado)


def test_bloco_incompleto_vira_nan_exceto_fim():
    s = mensal("2025-03-01", [1.0] * 10)  # mar a dez
    assert np.isnan(dados.anual(s, "media", "M", [2025])[2025])
    assert dados.anual(s, "fim", "M", [2025])[2025] == 1.0


def test_bloco_fora_do_ano_civil_e_trimestral():
    s = pd.Series(range(8), index=pd.date_range("2014-01-01", periods=8, freq="QS"), dtype=float)
    assert dados.agregar(s, "media", "Q", pd.Timestamp("2014-10-01")) == 4.5


def test_satelite_recupera_coeficientes_e_limita_regressores():
    rng = np.random.default_rng(1)
    qs = pd.period_range("2000Q1", periods=100, freq="Q")
    macro = pd.DataFrame(rng.normal(size=(100, 4)), index=qs, columns=satelites.MACRO)
    y = 2 + 3 * macro["pib"] - 1.5 * macro["selic"] + rng.normal(scale=0.01, size=100)
    eq = satelites.estimar(y, macro)
    assert eq["regressores"] == ("pib", "selic")
    assert eq["beta"] == pytest.approx([2, 3, -1.5], abs=0.02)
    assert eq["r2"] > 0.99 and eq["erro_padrao"] < 0.02
    assert (eq["pvalor"][1:] < 1e-6).all() and eq["n"] == 99  # a defasagem consome uma observação
    assert all(len([r for r in c if r != "lag"]) <= 2 for c in satelites.candidatos())
    linha = satelites.linha("x", "nivel", eq)
    assert {"n", "r2", "coef1_p", "coef2_p", "constante_p"} <= set(linha)


def _macro_sintetico(n=100, seed=1, desemprego=False):
    rng = np.random.default_rng(seed)
    qs = pd.period_range("2000Q1", periods=n, freq="Q")
    macro = pd.DataFrame(rng.normal(size=(n, 4)), index=qs, columns=satelites.MACRO)
    if desemprego:
        macro["desemprego"] = rng.normal(size=n)
    return macro


def test_equacao_com_sinal_violado_e_descartada():
    macro = _macro_sintetico()
    y = 2 + 3 * macro["pib"] + 0.4 * macro["ipca"] + np.random.default_rng(2).normal(scale=0.01, size=100)
    livre = satelites.estimar(y, macro)
    assert livre["regressores"][0] == "pib" and livre["beta"][1] > 0 and livre["descartadas"] == 0

    # PIB deve ter sinal negativo: nenhuma equação com PIB (coef. > 0) sobrevive
    restrita = satelites.estimar(y, macro, {"pib": "-"})
    assert "pib" not in restrita["regressores"]
    assert restrita["descartadas"] == 8  # 4 combinações com PIB (sozinho ou com outro), com e sem defasagem
    assert not satelites.violacoes(restrita["regressores"], restrita["beta"], {"pib": "-"})
    assert restrita["aicc"] > livre["aicc"]  # a restrição custa ajuste

    # sinal esperado coincide com o estimado: nada é descartado
    ok = satelites.estimar(y, macro, {"pib": "+", "ipca": "+"})
    assert ok["regressores"] == livre["regressores"] and ok["descartadas"] == 0

    # todas as equações violam: sem equação
    y_pos = 1 + sum(3 * macro[c] for c in satelites.MACRO)
    assert satelites.estimar(y_pos, macro, {c: "-" for c in satelites.MACRO}) is None


def test_violacoes_so_olha_regressores_com_sinal_esperado():
    beta = [0.0, 1.0, -2.0, 5.0]
    sinais = {"selic": "+", "pib": "-"}
    assert satelites.violacoes(("selic", "pib", "lag"), beta, sinais) == []
    assert len(satelites.violacoes(("pib", "selic", "lag"), beta, sinais)) == 2
    assert satelites.violacoes(("ipca", "cambio"), beta, sinais) == []  # sem restrição


def test_desemprego_so_e_candidato_se_declarado_e_presente():
    macro = _macro_sintetico(desemprego=True)
    rng = np.random.default_rng(3)
    y = 1 + 2 * macro["desemprego"] + rng.normal(scale=0.01, size=100)
    assert "desemprego" in satelites.estimar(y, macro, {"desemprego": "+"})["regressores"]
    assert "desemprego" not in satelites.estimar(y, macro)["regressores"]  # não declarado
    # declarado, mas desemprego com sinal errado: descartado
    errado = satelites.estimar(y, macro, {"desemprego": "-"})
    assert "desemprego" not in errado["regressores"] and errado["descartadas"] > 0
    # declarado, mas sem a coluna no macro: segue sem ele
    sem_coluna = satelites.estimar(y, macro.drop(columns="desemprego"), {"desemprego": "+"})
    assert "desemprego" not in sem_coluna["regressores"]
    linha = satelites.linha("x", "nivel", satelites.estimar(y, macro, {"desemprego": "+"}), {"desemprego": "+"})
    assert linha["sinais_esperados"] == "desemprego:+" and linha["descartadas_por_sinal"] >= 0


def test_satelite_projeta_com_defasagem():
    qs = pd.period_range("2020Q1", periods=6, freq="Q")
    macro = pd.DataFrame(1.0, index=qs, columns=satelites.MACRO)
    eq = {"regressores": ("pib", "lag"), "beta": np.array([1.0, 2.0, 0.5])}
    out = satelites.projetar(eq, macro, 10.0, qs[-1], qs[4])
    assert out.tolist() == [1 + 2 + 5, 1 + 2 + 0.5 * 8]


def sintetica_mensal(inicio="2000-01-01", fim="2026-11-01", freq="MS", seed=0, base_=5.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range(inicio, fim, freq=freq)
    return pd.Series(base_ + rng.normal(scale=0.3, size=len(idx)).cumsum() * 0.1, index=idx)


def test_base_e_exatamente_o_focus():
    from dadosmercadoestr.catalog import Indicator

    def ind(id_, fonte, freq, un, agg):
        return Indicator(id_, id_, "BRA", fonte, "1", freq, un, "nivel", True, "ok",
                         agregacao_anual=agg, adverso="alta")

    cat = [
        ind("ipca", "sgs", "M", "% a.m.", "composta"),
        ind("pib_real_aa", "sidra", "Q", "%", "media"),
        ind("selic_meta", "sgs", "D", "% a.a.", "fim"),
        ind("ptax", "sgs", "D", "R$/US$", "fim"),
        ind("primario_pib_sup", "sgs", "M", "% PIB", "fim"),
        ind("dbgg_pib", "sgs", "M", "% PIB", "fim"),
        ind("balanca_comercial", "sgs", "M", "US$", "soma"),
        ind("desemprego", "sgs", "M", "%", "media"),
    ]
    series = {
        "ipca": sintetica_mensal(seed=1, base_=0.4).clip(lower=0.05),
        "pib_real_aa": sintetica_mensal(fim="2026-07-01", freq="QS", seed=2, base_=2.0),
        "selic_meta": sintetica_mensal(fim="2026-12-18", freq="B", seed=3, base_=10.0),
        "ptax": sintetica_mensal(fim="2026-12-18", freq="B", seed=4, base_=4.0),
        "primario_pib_sup": sintetica_mensal(seed=5, base_=0.0),
        "dbgg_pib": sintetica_mensal(seed=6, base_=70.0),
        "balanca_comercial": sintetica_mensal(seed=7, base_=5e9),
        "desemprego": sintetica_mensal(seed=8, base_=9.0),
    }
    medianas = {  # id -> (prefixo, escala, [a0..a3])
        "ipca": ("focus_ipca", 1, [5.2, 4.1, 3.9, 3.5]),
        "pib_real_aa": ("focus_pib", 1, [1.7, 1.6, 1.9, 2.0]),
        "selic_meta": ("focus_selic", 1, [13.75, 12.5, 10.75, 10.0]),
        "ptax": ("focus_cambio", 1, [5.68, 5.55, 5.6, 5.61]),
        "primario_pib_sup": ("focus_primario", 1, [-0.5, -0.2, -0.15, 0.0001]),
        "dbgg_pib": ("focus_dbgg", 1, [83.7, 88.0541, 91.8919, 94.1271]),
        "balanca_comercial": ("focus_balanca", 1e9, [82.5, 82.5, 83.43, 88.86]),
    }
    for _, (prefixo, _e, vals) in medianas.items():
        for h, v in enumerate(vals):
            series[f"{prefixo}_a{h}"] = pd.Series([v], index=pd.DatetimeIndex(["2026-12-18"]))

    cen = base.construir(cat, series)
    for key, (_, escala, vals) in medianas.items():
        esperado = vals[1:]
        obtido = cen.valores.loc[key].to_numpy() / escala
        assert np.abs(obtido - esperado).max() < 0.001, key
        assert cen.origem[key] == "focus"
        assert cen.corrente[key] / escala == pytest.approx(vals[0])
    assert cen.origem["desemprego"] == "satelite"
    assert cen.valores.loc["desemprego"].notna().all()
    assert list(cen.satelites["indicador"]) == ["desemprego"]


def test_macro_trimestral_fecha_nos_anos_do_focus():
    series = {
        "ipca": sintetica_mensal(seed=1, base_=0.4).clip(lower=0.05),
        "pib_real_aa": sintetica_mensal(fim="2026-07-01", freq="QS", seed=2, base_=2.0),
        "selic_meta": sintetica_mensal(fim="2026-12-18", freq="B", seed=3, base_=10.0),
        "ptax": sintetica_mensal(fim="2026-12-18", freq="B", seed=4, base_=4.0),
    }
    anos = [2026, 2027, 2028, 2029]
    cam = {
        "ipca": pd.Series([5.2, 4.1, 3.9, 3.5], index=anos),
        "pib_real_aa": pd.Series([1.7, 1.6, 1.9, 2.0], index=anos),
        "selic_meta": pd.Series([13.75, 12.5, 10.75, 10.0], index=anos),
        "ptax": pd.Series([5.68, 5.55, 5.6, 5.61], index=anos),
    }
    m = base.macro_trimestral(series, cam, 2026, base.ANOS)
    assert not m.loc["2000Q2":].isna().any().any()
    for a in anos:
        ano = m[m.index.year == a]
        assert ano["pib"].mean() == pytest.approx(cam["pib_real_aa"][a])
        assert ((1 + ano["ipca"] / 100).prod() - 1) * 100 == pytest.approx(cam["ipca"][a])
        assert ano["selic"].iloc[-1] == pytest.approx(cam["selic_meta"][a])
        if a > 2026:  # variação do câmbio no ano = Focus(t) / Focus(t-1)
            assert ano["cambio"].sum() == pytest.approx(
                100 * np.log(cam["ptax"][a] / cam["ptax"][a - 1])
            )


def test_catalogo_define_agregacao_para_todo_icaap():
    assert [i.id for i in catalog.load() if i.icaap and not i.agregacao_anual] == []


def test_focus_usa_horizonte_relativo_a_data_da_pesquisa():
    series = {
        f"f_a{h}": pd.Series([float(h)], index=pd.DatetimeIndex(["2026-12-11"]))
        for h in range(4)
    }
    valores, data = base.focus(series, "f", [2027, 2029])
    assert valores.to_dict() == {2027: 1.0, 2029: 3.0}
    assert data == pd.Timestamp("2026-12-11")
