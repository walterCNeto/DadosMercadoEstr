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


def test_satelite_recupera_coeficientes_e_usa_no_maximo_dois():
    rng = np.random.default_rng(1)
    anos = range(2001, 2026)
    macro = pd.DataFrame(rng.normal(size=(25, 4)), index=anos, columns=satelites.MACRO)
    y = 2 + 3 * macro["pib"] - 1.5 * macro["selic"] + rng.normal(scale=0.01, size=25)
    eq = satelites.estimar(y, macro)
    assert eq["regressores"] == ("pib", "selic")
    assert eq["beta"] == pytest.approx([2, 3, -1.5], abs=0.02)
    assert eq["r2"] > 0.99 and eq["erro_padrao"] < 0.02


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
