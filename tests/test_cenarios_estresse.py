import numpy as np
import pandas as pd
import pytest

from dadosmercadoestr.cenarios import estresse

EP = estresse.Episodio("e", "E", pd.Timestamp("2010-01-01"), pd.Timestamp("2012-12-01"))


def mensal(inicio, por_ano):
    valores = np.repeat(np.array(por_ano, float), 12)
    return pd.Series(valores, index=pd.date_range(inicio, periods=len(valores), freq="MS"))


def test_ancora_em_diferenca_sem_tendencia_pre_episodio():
    # t0 = média de 2009; 2007-2008 não pesam
    s = mensal("2007-01-01", [4, 5, 6, 8, 9, 3])
    ch = estresse.ancora(s, "media", "M", "diff", EP)
    assert ch == pytest.approx([2, 3, -3])
    s2 = mensal("2007-01-01", [-50, 90, 6, 8, 9, 3])
    assert estresse.ancora(s2, "media", "M", "diff", EP) == pytest.approx(ch)
    assert estresse.aplicar([10, 10, 10], ch, "diff", 2.0) == pytest.approx([14, 16, 4])


def test_ancora_em_log():
    s = mensal("2007-01-01", [100, 100, 100, 50, 100, 200])
    ch = estresse.ancora(s, "media", "M", "log", EP)
    assert ch == pytest.approx(np.log([0.5, 1, 2]))
    assert estresse.aplicar([80, 80, 80], ch, "log") == pytest.approx([40, 80, 160])
    assert estresse.aplicar([80], ch[:1], "log", 2.0) == pytest.approx([20])


def test_ancora_fim_usa_valor_em_t0():
    idx = pd.date_range("2008-01-01", "2012-12-01", freq="MS")
    s = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    ch = estresse.ancora(s, "fim", "M", "diff", EP)
    t0 = s["2009-12-01"]  # última observação antes da janela
    assert ch == pytest.approx([s["2010-12-01"] - t0, s["2011-12-01"] - t0, s["2012-12-01"] - t0])


def test_sem_dado_em_t0_ou_no_episodio_vira_nan():
    ch = estresse.ancora(mensal("2011-01-01", [1, 2]), "media", "M", "diff", EP)
    assert np.isnan(ch).all()  # nada antes do episódio
    ch = estresse.ancora(mensal("2009-01-01", [1, 3]), "media", "M", "diff", EP)
    assert ch[0] == 2 and np.isnan(ch[1:]).all()


@pytest.mark.parametrize(
    "adverso,bruto,esperado",
    [
        ("alta", [1, -2, 3], [1, 1, 3]),
        ("alta", [-1, 2, -0.5], [0, 2, 2]),  # começa favorável: fica em zero
        ("baixa", [-1, 2, -3], [-1, -1, -3]),
        ("baixa", [1, -0.5, -0.2], [0, -0.5, -0.5]),
    ],
)
def test_trava_mantem_o_mais_adverso_ate_o_ano(adverso, bruto, esperado):
    assert estresse.travar(bruto, adverso) == pytest.approx(esperado)


def test_trava_nan_e_adverso_invalido():
    out = estresse.travar([2, np.nan, 1], "alta")
    assert out[0] == 2 and np.isnan(out[1]) and out[2] == 2
    with pytest.raises(ValueError):
        estresse.travar([1], "lado")


def test_choque_com_e_sem_trava():
    s = mensal("2007-01-01", [4, 5, 6, 8, 9, 3])  # choques brutos 2, 3, -3
    assert estresse.choque(s, "media", "M", "diff", EP, "alta") == pytest.approx([2, 3, 3])
    assert estresse.choque(s, "media", "M", "diff", EP, "alta", trava=False) == pytest.approx([2, 3, -3])
    # adverso para baixo: o choque positivo inicial é favorável e vira zero
    assert estresse.choque(s, "media", "M", "diff", EP, "baixa") == pytest.approx([0, 0, -3])


def test_choque_cds_e_embi_dividido_por_100():
    assert estresse.choque_cds([150, 300, -50]) == pytest.approx([1.5, 3.0, -0.5])
    assert estresse.aplicar([3.0, 3.0, 3.0], estresse.choque_cds([150, 300, 300]), "diff") == pytest.approx(
        [4.5, 6.0, 6.0]
    )


def test_travar_ano_zera_o_favoravel_sem_carregar_o_pior():
    assert estresse.travar_ano([1, -2, 3], "alta") == pytest.approx([1, 0, 3])
    assert estresse.travar_ano([-1, 2, -3], "baixa") == pytest.approx([-1, 0, -3])
    out = estresse.travar_ano([2, np.nan, -1], "alta")
    assert out[0] == 2 and np.isnan(out[1]) and out[2] == 0
    with pytest.raises(ValueError):
        estresse.travar_ano([1], "lado")


def test_choque_por_tipo_choque():
    s = mensal("2007-01-01", [4, 5, 6, 8, 9, 3])  # choques brutos 2, 3, -3
    assert estresse.choque(s, "media", "M", "diff", EP, "alta", tipo_choque="nivel") == pytest.approx([2, 3, 3])
    assert estresse.choque(s, "media", "M", "diff", EP, "alta", tipo_choque="taxa") == pytest.approx([2, 3, 0])
    assert estresse.choque(s, "media", "M", "diff", EP, "alta", trava=False, tipo_choque="taxa") == pytest.approx([2, 3, -3])
    with pytest.raises(ValueError):
        estresse.choque(s, "media", "M", "diff", EP, "alta", tipo_choque="x")


def test_config_do_projeto_aponta_episodio_existente():
    cfg = estresse.carregar_config()
    assert cfg["episodio_icaap"] == "recessao_2014" and cfg["justificativa"].strip()
    assert cfg["episodio_icaap"] in [e.id for e in estresse.carregar_episodios()]


def test_pib_acumulado_compoe():
    assert estresse.pib_acumulado([10, 10, -10]) == pytest.approx(8.9)


def test_episodios_do_projeto_tem_36_meses():
    ids = [e.id for e in estresse.carregar_episodios()]
    assert ids == ["confianca_2001", "gfc_2008", "recessao_2014", "covid_2020"]
