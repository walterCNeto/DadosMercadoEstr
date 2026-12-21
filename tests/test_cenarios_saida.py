import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from dadosmercadoestr.catalog import Indicator
from dadosmercadoestr.cenarios import base, estresse, saida
from dadosmercadoestr.cli import app


def indicador(id_, freq="M", adverso="baixa", unidade="%", agg="media", tipo_choque="nivel"):
    return Indicator(id_, id_.upper(), "BRA", "sgs", "1", freq, unidade, "nivel", True, "ok",
                     agregacao_anual=agg, adverso=adverso, tipo_choque=tipo_choque)


def serie(inicio, freq="MS", valor=2.0):
    idx = pd.date_range(inicio, "2012-12-31", freq=freq)
    return pd.Series(np.where(idx.year >= 2010, -valor, valor), index=idx)


def test_tabela_sinaliza_nan_e_arredonda(tmp_path):
    cat = [indicador("pib_real_aa", "Q", tipo_choque="taxa"), indicador("novo")]
    series = {"pib_real_aa": serie("2007-01-01", "QS"), "novo": serie("2011-01-01")}
    cen = base.Base(
        pd.DataFrame(1.23456, index=["pib_real_aa", "novo"], columns=list(base.ANOS)),
        {"pib_real_aa": "focus", "novo": "satelite"},
        {"pib_real_aa": "", "novo": ""},
        pd.DataFrame(), pd.Timestamp("2026-12-11"), pd.Series(dtype=float),
    )
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    tabela, _ = saida.montar(cat, series, cen, ep)
    t = tabela.set_index("indicador")
    assert t.at["pib_real_aa", "2027_base"] == 1.235
    assert t.at["pib_real_aa", "2027_estresse"] == -2.765
    assert np.isnan(t.at["novo", "2027_estresse"])
    assert "SEM ESTRESSE (sem satélite nem driver): 2027, 2028, 2029" in t.at["novo", "sinalizacao"]
    assert list(t.index) == ["pib_real_aa", "novo"]

    caminho = tmp_path / "t.xlsx"
    saida.gravar_xlsx(caminho, tabela, pd.DataFrame({"campo": ["a"], "valor": [1]}), pd.DataFrame())
    lido = pd.read_excel(caminho, sheet_name="cenarios", keep_default_na=False)
    assert lido.loc[1, "2027_estresse"] == "NaN"


def test_cli_lista_episodios():
    out = CliRunner().invoke(app, ["cenarios", "listar-episodios"])
    assert out.exit_code == 0
    assert "recessao_2014" in out.output


def _cenario(ids, valores):
    return base.Base(
        pd.DataFrame(valores, index=ids, columns=list(base.ANOS)),
        {i: "x" for i in ids}, {i: "" for i in ids},
        pd.DataFrame(), pd.Timestamp("2026-12-11"), pd.Series(dtype=float),
    )


def test_cds_recebe_choque_do_embi_em_pb_sobre_100_com_trava():
    cat = [
        indicador("pib_real_aa", "Q"),
        indicador("embi_br", adverso="alta", unidade="pontos-base"),
        indicador("cds_5a", adverso="alta"),
    ]
    cat[1] = indicador("embi_br", adverso="alta", unidade="pontos-base")
    idx = pd.date_range("2009-01-01", "2012-12-01", freq="MS")
    por_ano = {2009: 200, 2010: 300, 2011: 250, 2012: 400}  # Δ: +100, +50, +200
    embi = pd.Series([por_ano[d.year] for d in idx], index=idx, dtype=float)
    pib = pd.Series(2.0, index=pd.date_range("2009-01-01", "2012-10-01", freq="QS"))
    series = {"pib_real_aa": pib, "embi_br": embi, "cds_5a": pd.Series(3.0, index=idx)}
    cen = _cenario(["pib_real_aa", "embi_br", "cds_5a"],
                   [[1.0] * 3, [228.0] * 3, [3.0] * 3])
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    tabela, _ = saida.montar(cat, series, cen, ep)
    t = tabela.set_index("indicador")
    # trava: Δ EMBI = 100, 100 (não volta a 50), 200
    assert [t.at["embi_br", f"{a}_estresse"] for a in base.ANOS] == [328.0, 328.0, 428.0]
    assert [t.at["cds_5a", f"{a}_estresse"] for a in base.ANOS] == pytest.approx([4.0, 4.0, 5.0])
    assert t.at["cds_5a", "sinalizacao"] == ""
    # sem trava o recuo de 2011 aparece, e sem premissa conservadora o cds acompanha
    tabela, _ = saida.montar(cat, series, cen, ep, trava=False)
    t = tabela.set_index("indicador")
    assert [t.at["cds_5a", f"{a}_estresse"] for a in base.ANOS] == pytest.approx([4.0, 3.5, 5.0])


def test_trava_evita_lado_favoravel_e_desligada_sinaliza():
    cat = [indicador("pib_real_aa", "Q", tipo_choque="taxa"), indicador("selic_meta", adverso="alta")]
    idx = pd.date_range("2009-01-01", "2012-12-01", freq="MS")
    # selic cai no 1º ano do episódio (favorável) e sobe depois
    por_ano = {2009: 8, 2010: 6, 2011: 9, 2012: 12}
    selic = pd.Series([por_ano[d.year] for d in idx], index=idx, dtype=float)
    pib = pd.Series(2.0, index=pd.date_range("2009-01-01", "2012-10-01", freq="QS"))
    series = {"pib_real_aa": pib, "selic_meta": selic}
    cen = _cenario(["pib_real_aa", "selic_meta"], [[1.0] * 3, [7.0] * 3])
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    tabela, _ = saida.montar(cat, series, cen, ep)
    assert saida.lado_favoravel(tabela).empty
    t = tabela.set_index("indicador")
    assert [t.at["selic_meta", f"{a}_estresse"] for a in base.ANOS] == [7.0, 8.0, 11.0]
    tabela, _ = saida.montar(cat, series, cen, ep, trava=False)
    fav = saida.lado_favoravel(tabela)
    assert fav["indicador"].tolist() == ["selic_meta"] and fav["anos"].tolist() == ["2027"]


def test_catalogo_exige_adverso_nos_icaap():
    from dadosmercadoestr import catalog

    cat = catalog.load()
    assert all(i.adverso in ("alta", "baixa", "neutro") for i in cat if i.icaap)
    assert {i.id for i in cat if i.adverso == "neutro"} == {
        "endividamento_pf_renda", "credito_total_pib", "credito_pj_pib", "credito_pf_pib"}
    entradas = catalog.load_raw()
    ruim = next(e for e in entradas if e.get("icaap"))
    ruim = {**ruim, "adverso": ""}
    assert any("adverso" in m for m in catalog.validate([ruim]))


def test_adverso_neutro_fica_fora_do_lado_favoravel_e_da_trava():
    # base 10, estresse 5: seria favorável para qualquer sentido; neutro não sinaliza
    assert saida.favoravel("neutro", [10.0] * 3, [5.0, 10.0, 15.0]).tolist() == [False] * 3
    assert saida.favoravel("alta", [10.0] * 3, [5.0, 10.0, 15.0]).tolist() == [True, False, False]
    # replay de um neutro não passa pela trava: o choque favorável é mantido
    idx = pd.date_range("2009-01-01", "2012-12-01", freq="MS")
    s = pd.Series([{2009: 5, 2010: 3, 2011: 8, 2012: 6}[d.year] for d in idx], index=idx, dtype=float)
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    assert estresse.choque(s, "media", "M", "diff", ep, "neutro") == pytest.approx([-2, 3, 1])
    assert estresse.choque(s, "media", "M", "diff", ep, "alta") == pytest.approx([0, 3, 3])
    cat = [indicador("pib_real_aa", "Q", tipo_choque="taxa"), indicador("ipca", adverso="neutro")]
    pib = pd.Series(2.0, index=pd.date_range("2009-01-01", "2012-10-01", freq="QS"))
    cen = _cenario(["pib_real_aa", "ipca"], [[1.0] * 3, [7.0] * 3])
    tabela, _ = saida.montar(cat, {"pib_real_aa": pib, "ipca": s}, cen, ep)
    assert saida.lado_favoravel(tabela).empty
    assert "FAVORÁVEL" not in tabela.set_index("indicador").at["ipca", "sinalizacao"]


def test_catalogo_valida_sinais_esperados():
    from dadosmercadoestr import catalog

    por_id = {i.id: i for i in catalog.load()}
    for key in ("inad_pf_livres", "inad_pj_livres", "inad_total_livres"):
        assert por_id[key].sinais_esperados == {"selic": "+", "pib": "-", "desemprego": "+"}
    assert por_id["desemprego"].sinais_esperados == {"pib": "-"}
    assert not [i for i in por_id.values() if i.sinais_esperados and not i.id.startswith(("inad_", "desemprego"))]
    base_ = next(e for e in catalog.load_raw() if e["id"] == "desemprego")
    assert not any("sinais" in m for m in catalog.validate([base_]))
    for ruim in ({"pib": "?"}, {"juros": "+"}, ["pib"]):
        msgs = catalog.validate([{**base_, "sinais_esperados": ruim}])
        assert any("sinais_esperados" in m for m in msgs), ruim


def test_catalogo_exige_tipo_choque_nos_icaap():
    from dadosmercadoestr import catalog

    cat = catalog.load()
    taxa = {i.id for i in cat if i.tipo_choque == "taxa"}
    assert taxa == {"pib_real_aa", "ipca", "ipca_livres", "igpm", "pib_eua"}
    assert all(i.tipo_choque in ("nivel", "taxa") for i in cat if i.icaap)
    ruim = {**next(e for e in catalog.load_raw() if e.get("icaap")), "tipo_choque": ""}
    assert any("tipo_choque" in m for m in catalog.validate([ruim]))
    ruim["tipo_choque"] = "outro"
    assert any("inválido" in m for m in catalog.validate([ruim]))


def test_taxa_trava_ano_a_ano_e_nivel_carrega_o_maximo():
    # mesma série e mesmo sentido adverso (alta): Δ vs t0 = -1, +3, +1
    idx = pd.date_range("2009-01-01", "2012-12-01", freq="MS")
    por_ano = {2009: 5, 2010: 4, 2011: 8, 2012: 6}
    s = pd.Series([por_ano[d.year] for d in idx], index=idx, dtype=float)
    pib = pd.Series(2.0, index=pd.date_range("2009-01-01", "2012-10-01", freq="QS"))
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    for tipo, esperado in (("nivel", [7.0, 10.0, 10.0]), ("taxa", [7.0, 10.0, 8.0])):
        cat = [indicador("pib_real_aa", "Q", tipo_choque="taxa"),
               indicador("ipca", adverso="alta", tipo_choque=tipo)]
        cen = _cenario(["pib_real_aa", "ipca"], [[1.0] * 3, [7.0] * 3])
        tabela, _ = saida.montar(cat, {"pib_real_aa": pib, "ipca": s}, cen, ep)
        t = tabela.set_index("indicador")
        assert [t.at["ipca", f"{a}_estresse"] for a in base.ANOS] == esperado, tipo
        assert t.at["ipca", "sinalizacao"] == ""
