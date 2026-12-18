import numpy as np
import pandas as pd
from typer.testing import CliRunner

from dadosmercadoestr.catalog import Indicator
from dadosmercadoestr.cenarios import base, estresse, saida
from dadosmercadoestr.cli import app


def indicador(id_, freq="M"):
    return Indicator(id_, id_.upper(), "BRA", "sgs", "1", freq, "%", "nivel", True, "ok",
                     agregacao_anual="media")


def serie(inicio, freq="MS", valor=2.0):
    idx = pd.date_range(inicio, "2012-12-31", freq=freq)
    return pd.Series(np.where(idx.year >= 2010, -valor, valor), index=idx)


def test_tabela_sinaliza_nan_e_arredonda(tmp_path):
    cat = [indicador("pib_real_aa", "Q"), indicador("novo")]
    series = {"pib_real_aa": serie("2007-01-01", "QS"), "novo": serie("2011-01-01")}
    cen = base.Base(
        pd.DataFrame(1.23456, index=["pib_real_aa", "novo"], columns=list(base.ANOS)),
        {"pib_real_aa": "focus", "novo": "satelite"},
        {"pib_real_aa": "", "novo": ""},
        pd.DataFrame(), pd.Timestamp("2026-12-11"), pd.Series(dtype=float),
    )
    ep = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))
    tabela, escolhido, _ = saida.montar(cat, series, cen, [ep])
    t = tabela.set_index("indicador")
    assert escolhido.id == "e"
    assert t.at["pib_real_aa", "2027_base"] == 1.235
    assert t.at["pib_real_aa", "2027_estresse"] == -2.765
    assert np.isnan(t.at["novo", "2027_estresse"])
    assert "SEM DADO no episódio: 2027, 2028, 2029" in t.at["novo", "sinalizacao"]
    assert list(t.index) == ["pib_real_aa", "novo"]

    caminho = tmp_path / "t.xlsx"
    saida.gravar_xlsx(caminho, tabela, pd.DataFrame({"campo": ["a"], "valor": [1]}), pd.DataFrame())
    lido = pd.read_excel(caminho, sheet_name="cenarios", keep_default_na=False)
    assert lido.loc[1, "2027_estresse"] == "NaN"


def test_cli_lista_episodios():
    out = CliRunner().invoke(app, ["cenarios", "listar-episodios"])
    assert out.exit_code == 0
    assert "recessao_2014" in out.output
