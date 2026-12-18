import numpy as np
import pandas as pd
import pytest

from dadosmercadoestr.cenarios import estresse

EP = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))


def mensal(inicio, por_ano):
    valores = np.repeat(np.array(por_ano, float), 12)
    return pd.Series(valores, index=pd.date_range(inicio, periods=len(valores), freq="MS"))


def test_choque_em_diferenca():
    s = mensal("2007-01-01", [4, 5, 6, 8, 9, 3])
    ch, n = estresse.choque(s, "media", "M", "diff", EP)
    assert n == 3
    assert ch == pytest.approx([3, 4, -2])
    assert estresse.aplicar([10, 10, 10], ch, "diff", 2.0) == pytest.approx([16, 18, 6])


def test_choque_em_log():
    s = mensal("2007-01-01", [100, 100, 100, 50, 100, 200])
    ch, _ = estresse.choque(s, "media", "M", "log", EP)
    assert ch == pytest.approx(np.log([0.5, 1, 2]))
    assert estresse.aplicar([80, 80, 80], ch, "log") == pytest.approx([40, 80, 160])
    assert estresse.aplicar([80], ch[:1], "log", 2.0) == pytest.approx([20])


def test_sem_dado_no_episodio_vira_nan():
    s = mensal("2011-01-01", [1, 2])  # nada antes do episódio
    ch, n = estresse.choque(s, "media", "M", "diff", EP)
    assert n == 0 and np.isnan(ch).all()
    ch, n = estresse.choque(mensal("2008-01-01", [1, 1, 2]), "media", "M", "diff", EP)
    assert n == 2  # tendência parcial
    assert ch[0] == 1 and np.isnan(ch[1:]).all()


def test_escolhe_menor_pib_acumulado_e_ignora_incompleto():
    avaliacao = pd.DataFrame(
        {"pib_acum_estresse": [2.0, -5.0, np.nan]}, index=["a", "b", "c"]
    )
    assert estresse.pior_episodio(avaliacao) == "b"
    with pytest.raises(ValueError):
        estresse.pior_episodio(avaliacao.loc[["c"]])


def test_pib_acumulado_compoe():
    assert estresse.pib_acumulado([10, 10, -10]) == pytest.approx(8.9)


def test_episodios_do_projeto_tem_36_meses():
    ids = [e.id for e in estresse.carregar_episodios()]
    assert ids == ["confianca_2001", "gfc_2008", "recessao_2014", "covid_2020"]
