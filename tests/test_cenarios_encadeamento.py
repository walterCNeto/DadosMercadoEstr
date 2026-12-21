"""Driver -> satélite no estresse e identidade da dívida."""

import copy

import numpy as np
import pandas as pd
import pytest

from dadosmercadoestr.catalog import Indicator
from dadosmercadoestr.cenarios import base, estresse, saida

EP = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))


def ind(id_, fonte, freq, un, agg, adverso, tc="nivel", sinais=None):
    return Indicator(id_, id_, "BRA", fonte, "1", freq, un, "nivel", True, "ok",
                     agregacao_anual=agg, adverso=adverso, tipo_choque=tc,
                     sinais_esperados=sinais or {})


def sint(fim="2026-11-01", freq="MS", seed=0, base_=5.0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2000-01-01", fim, freq=freq)
    return pd.Series(base_ + rng.normal(scale=0.3, size=len(idx)).cumsum() * 0.1, index=idx)


@pytest.fixture(scope="module")
def _construido():
    cat = [
        ind("ipca", "sgs", "M", "% a.m.", "composta", "alta", "taxa"),
        ind("pib_real_aa", "sidra", "Q", "%", "media", "baixa", "taxa"),
        ind("selic_meta", "sgs", "D", "% a.a.", "fim", "alta"),
        ind("ptax", "sgs", "D", "R$/US$", "fim", "alta"),
        ind("primario_pib_sup", "sgs", "M", "% PIB", "fim", "baixa"),
        ind("dbgg_pib", "sgs", "M", "% PIB", "fim", "alta"),
        ind("balanca_comercial", "sgs", "M", "US$", "soma", "baixa"),
        ind("desemprego", "sgs", "M", "%", "media", "alta"),
        ind("inad_x", "sgs", "M", "%", "media", "alta", sinais={"desemprego": "+"}),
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
    rng = np.random.default_rng(9)  # 2º estágio: inadimplência = 1 + 0,8·desemprego + ruído
    series["inad_x"] = 1 + 0.8 * series["desemprego"] + rng.normal(scale=0.01, size=len(series["desemprego"]))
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


@pytest.fixture
def cenario(_construido):
    cat, series, cen = _construido
    return cat, series, copy.deepcopy(cen)  # os testes trocam equações


def trocar_eq(cen, key, beta, regs, r2=0.9):
    cen.eqs[key]["eq"] = {"beta": np.array(beta, float), "regressores": regs, "r2": r2, "n": 99}


def replay_do_episodio(cat, series, cen, key):
    i = next(i for i in cat if i.id == key)
    forma = base.forma_choque(i, series[key])
    ch = estresse.choque(series[key], i.agregacao_anual, i.frequencia, forma, EP, i.adverso,
                         True, i.tipo_choque)
    return estresse.aplicar(cen.valores.loc[key].to_numpy(float), ch, forma)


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

    # equação conhecida: desemprego = 1 − 0,5·PIB (trimestral, sem defasagem)
    trocar_eq(cen, "desemprego", [1.0, -0.5], ("pib",), r2=1.0)
    est = saida.estressar(cat, series, cen, EP)
    pib_est, pib_base = est.caminho["pib_real_aa"], cen.valores.loc["pib_real_aa"].to_numpy()
    assert (pib_est < pib_base - 1).all()  # o driver foi de fato estressado
    assert est.detalhe["desemprego"]["satelite"] == pytest.approx(1.0 - 0.5 * pib_est)
    assert est.regra["pib_real_aa"].startswith("driver")


def test_piso_conservador_fica_com_o_mais_adverso_e_reporta_os_dois(cenario):
    cat, series, cen = cenario
    rep = replay_do_episodio(cat, series, cen, "desemprego")
    assert not np.allclose(rep, cen.valores.loc["desemprego"].to_numpy())  # o episódio mexe na série

    trocar_eq(cen, "desemprego", [100.0], (), r2=0.9)  # satélite muito acima do replay
    est = saida.estressar(cat, series, cen, EP)
    assert est.caminho["desemprego"] == pytest.approx(est.detalhe["desemprego"]["satelite"])
    assert est.detalhe["desemprego"]["replay"] == pytest.approx(rep)
    assert est.regra["desemprego"].startswith("piso conservador")

    trocar_eq(cen, "desemprego", [-100.0], (), r2=0.9)  # satélite muito abaixo: vale base + Δ
    est = saida.estressar(cat, series, cen, EP)
    assert est.caminho["desemprego"] == pytest.approx(rep)
    assert est.detalhe["desemprego"]["satelite"] == pytest.approx([-100.0] * 3)
    meta = dict(saida.linhas_estresse(est))
    linha = next(v for k, v in meta.items() if k.startswith("piso conservador: desemprego"))
    assert "satélite [-100.000" in linha and "base + Δ episódio" in linha


def test_mais_adverso_ano_a_ano():
    assert estresse.mais_adverso("alta", [1, 5, np.nan], [3, 2, 4]) == pytest.approx([3, 5, 4])
    assert estresse.mais_adverso("baixa", [1, 5, np.nan], [3, 2, 4]) == pytest.approx([1, 2, 4])
    with pytest.raises(ValueError):
        estresse.mais_adverso("neutro", [1], [2])


def test_r2_baixo_estressa_por_replay_e_lista_nos_metadados(cenario):
    cat, series, cen = cenario
    rep = replay_do_episodio(cat, series, cen, "desemprego")
    trocar_eq(cen, "desemprego", [100.0], (), r2=0.10)  # satélite alto, mas R² abaixo de 0,30
    est = saida.estressar(cat, series, cen, EP)
    assert est.caminho["desemprego"] == pytest.approx(rep)  # replay, mesmo com o satélite acima
    assert est.por_replay == [("desemprego", 0.10)]
    assert est.regra["desemprego"].startswith("replay do episódio")
    meta = dict(saida.linhas_estresse(est))
    assert "desemprego (R² 0.10)" in meta["satélites com R² < 0.30: estresse por replay do episódio"]
    # na base o satélite continua valendo
    assert cen.origem["desemprego"] == "satelite"
    # R² no limite (0,30) ainda usa o satélite
    trocar_eq(cen, "desemprego", [100.0], (), r2=estresse.R2_MINIMO)
    assert saida.estressar(cat, series, cen, EP).por_replay == []


def test_desemprego_estressado_entra_na_inadimplencia(cenario):
    cat, series, cen = cenario
    assert "desemprego" in cen.eqs["inad_x"]["eq"]["regressores"]  # 2º estágio na base
    assert "desemprego" in cen.macro_q and cen.macro_q["desemprego"].loc["2027Q1":].notna().all()
    # satélite do desemprego baixo e fora do R² baixo: o piso (replay) o puxa para cima
    trocar_eq(cen, "desemprego", [1.0], (), r2=0.9)
    est = saida.estressar(cat, series, cen, EP)
    assert est.caminho["desemprego"] == pytest.approx(est.detalhe["desemprego"]["replay"])
    macro = base.macro_estresse(cen, est.caminho)
    q_sat = base.reprojetar_satelite(cen, "desemprego", macro)[1]
    sem_ajuste = base.reprojetar_satelite(cen, "inad_x", macro.assign(desemprego=q_sat))[0]
    macro["desemprego"] = base.ajustar_trimestral(q_sat, est.caminho["desemprego"], "media")
    com_ajuste = base.reprojetar_satelite(cen, "inad_x", macro)[0]
    assert est.caminho["inad_x"] == pytest.approx(com_ajuste)
    assert (com_ajuste > sem_ajuste + 0.1).all()  # coef. positivo: desemprego estressado pesa


def test_ajustar_trimestral_fecha_a_media_anual():
    q = pd.Series(np.arange(12, dtype=float), index=pd.period_range("2027Q1", periods=12, freq="Q"))
    out = base.ajustar_trimestral(q, [10.0, np.nan, 3.0], "media")
    assert out.loc["2027Q1":"2027Q4"].mean() == pytest.approx(10.0)
    assert out.loc["2028Q1":"2028Q4"].tolist() == q.loc["2028Q1":"2028Q4"].tolist()
    assert out.loc["2029Q1":"2029Q4"].mean() == pytest.approx(3.0)
    with pytest.raises(ValueError):
        base.ajustar_trimestral(q, [1, 1, 1], "fim")


def test_divida_do_estresse_usa_identidade_com_primario_estressado_e_o_mesmo_s(cenario):
    cat, series, cen = cenario
    est = saida.estressar(cat, series, cen, EP)
    macro = base.macro_estresse(cen, est.caminho)
    esperado = base.dinamica_divida(
        cen.corrente["dbgg_pib"], base.selic_media(macro), est.caminho["ipca"],
        est.caminho["pib_real_aa"], est.caminho["primario_pib_sup"], spread=cen.spread_divida,
    )
    assert est.caminho["dbgg_pib"] == pytest.approx(esperado)
    assert "primário estressado" in est.regra["dbgg_pib"] and f"{cen.spread_divida:.3f}" in est.regra["dbgg_pib"]
    assert not np.allclose(est.caminho["primario_pib_sup"], cen.valores.loc["primario_pib_sup"])
    # sem choque, a identidade do estresse coincide com a checagem da base
    zero = saida.estressar(cat, series, cen, EP, severidade=0.0)
    assert zero.caminho["dbgg_pib"] == pytest.approx(base.divida_base(cen))


def test_calibracao_do_juro_implicito_recupera_s():
    selic, ipca, pib, prim = [13.0, 11.0, 10.0], [4.0, 3.5, 3.0], [1.5, 2.0, 2.0], [-0.5, -0.2, 0.0]
    focus = base.dinamica_divida(80.0, selic, ipca, pib, prim, spread=2.3)
    s = base.calibrar_spread(80.0, selic, ipca, pib, prim, focus)
    assert s == pytest.approx(2.3, abs=1e-5)
    assert base.dinamica_divida(80.0, selic, ipca, pib, prim, spread=s) == pytest.approx(focus, abs=1e-6)
    # alvo inconsistente com qualquer s: mínimos quadrados, s é o mínimo do erro
    alvo = focus + np.array([0.5, -0.5, 0.3])
    s2 = base.calibrar_spread(80.0, selic, ipca, pib, prim, alvo)
    erro = lambda x: ((base.dinamica_divida(80.0, selic, ipca, pib, prim, spread=x) - alvo) ** 2).sum()  # noqa: E731
    assert erro(s2) <= min(erro(s2 - 0.01), erro(s2 + 0.01))
    assert np.isnan(base.calibrar_spread(80.0, [np.nan, 1, 1], ipca, pib, prim, focus))


def test_base_calibra_s_e_a_identidade_chega_mais_perto_do_focus(cenario):
    _, _, cen = cenario
    assert np.isfinite(cen.spread_divida)
    ident = base.divida_base(cen)
    focus = cen.valores.loc["dbgg_pib"].to_numpy()
    sem_s = base.dinamica_divida(cen.corrente["dbgg_pib"], base.selic_media(cen.macro_q),
                                 cen.valores.loc["ipca"], cen.valores.loc["pib_real_aa"],
                                 cen.valores.loc["primario_pib_sup"])
    assert ((ident - focus) ** 2).sum() <= ((sem_s - focus) ** 2).sum() + 1e-12
    assert len(saida.checagem_dbgg(cen)) == len(base.ANOS)


def test_primario_e_balanca_sao_drivers_com_replay(cenario):
    cat, series, cen = cenario
    tabela, est = saida.montar(cat, series, cen, EP)
    t = tabela.set_index("indicador")
    for key in ("primario_pib_sup", "balanca_comercial"):
        assert est.regra[key] == "driver: choque do episódio (nivel)"
        assert not np.isnan(est.caminho[key]).any()
        assert est.caminho[key] == pytest.approx(replay_do_episodio(cat, series, cen, key))
        assert "SEM" not in t.at[key, "sinalizacao"]
    assert t[[f"{a}_estresse" for a in base.ANOS]].notna().all().all()


def test_checagem_do_dbgg_nos_metadados(cenario):
    _, _, cen = cenario
    linhas = saida.checagem_dbgg(cen)
    assert len(linhas) == len(base.ANOS) and "diferença" in linhas[0][1]
    ident = base.divida_base(cen)
    focus = cen.valores.loc["dbgg_pib"].to_numpy()
    assert f"{ident[0] - focus[0]:+.3f}" in linhas[0][1]
