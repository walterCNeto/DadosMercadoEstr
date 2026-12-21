"""app/formatos.py: formatação pt-BR (sem Streamlit)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import formatos as f  # noqa: E402

M = f.MENOS


def test_moeda_sufixo_automatico():
    assert f.fmt_valor(7663734603, "moeda_usd") == "US$ 7,7 bi"
    assert f.fmt_valor(7466155, "moeda_brl", 1e6) == "R$ 7,5 tri"
    assert f.fmt_valor(4.2, "moeda_usd", 1e9) == "US$ 4,2 bi"          # Focus: US$ bilhões
    assert f.fmt_valor(-29_000_000_000, "moeda_brl") == f"{M}R$ 29,0 bi"
    assert f.fmt_valor(-29000, "moeda_brl", 1e6) == f"{M}R$ 29,0 bi"
    assert f.fmt_valor(15_300_000, "moeda_brl") == "R$ 15,3 mi"
    assert f.fmt_valor(2_500, "moeda_brl") == "R$ 2,5 mil"
    assert f.fmt_valor(950, "moeda_brl") == "R$ 950,0"
    assert f.fmt_valor(999_960_000, "moeda_brl") == "R$ 1,0 bi"        # arredonda para a unidade seguinte
    assert f.fmt_valor(1_234_000_000_000_000, "moeda_brl") == "R$ 1.234,0 tri"


def test_demais_formatos():
    assert f.fmt_valor(13.75, "pct") == "13,75%"
    assert f.fmt_valor(-0.5, "pct") == f"{M}0,50%"
    assert f.fmt_valor(2.93, "bp", bp_de_pct=True) == "293 p.b."
    assert f.fmt_valor(262, "bp") == "262 p.b."
    assert f.fmt_valor(165026, "pontos") == "165.026 pts"
    assert f.fmt_valor(103.456, "indice") == "103,5"
    assert f.fmt_valor(5.4321, "cambio_brl") == "R$ 5,43"
    assert f.fmt_valor(1.08504, "cambio_4c") == "1,0850"
    assert f.fmt_valor(float("nan"), "pct") == "—" and f.fmt_valor(None, "moeda_brl") == "—"
    with pytest.raises(ValueError):
        f.fmt_valor(1, "xyz")


def test_diferencas_e_variacoes():
    assert f.fmt_diferenca(0.25, "pct") == "+0,25 p.p."
    assert f.fmt_diferenca(-1.5, "pct") == f"{M}1,50 p.p."
    assert f.fmt_diferenca(0.001, "pct") == "0,00 p.p."                 # arredonda para zero: sem sinal
    assert f.fmt_diferenca(0.12, "bp", bp_de_pct=True) == "+12 p.b."
    assert f.fmt_diferenca(3e9, "moeda_brl") == "+R$ 3,0 bi"
    assert f.fmt_variacao_pct(0.84) == "+0,8%" and f.fmt_variacao_pct(-12.34) == f"{M}12,3%"
    assert f.variacao(129, 128, "indice") == ("+0,8%", pytest.approx(0.78125))
    assert f.variacao(14.0, 13.75, "pct")[0] == "+0,25 p.p."             # taxa: sempre diferença
    assert f.variacao(-5e9, -8e9, "moeda_usd", diferenca=True)[0] == "+US$ 3,0 bi"
    assert f.variacao(1, None, "pct") == ("—", None)


def test_seta_e_cor_pelo_campo_adverso():
    assert f.seta_cor(0.3, "alta") == ("▲", "vermelho")                  # inadimplência subindo: adverso
    assert f.seta_cor(-0.3, "alta") == ("▼", "verde")
    assert f.seta_cor(-0.3, "baixa") == ("▼", "vermelho")                # PIB caindo: adverso
    assert f.seta_cor(0.3, "baixa") == ("▲", "verde")
    assert f.seta_cor(0.3, "neutro") == ("▲", "cinza") and f.seta_cor(0.3, "") == ("▲", "cinza")
    assert f.seta_cor(0, "alta") == ("", "cinza") and f.seta_cor(None, "alta") == ("", "cinza")


def test_datas():
    assert f.fmt_data("2026-11-01", "M") == "nov/26"
    assert f.fmt_data("2026-09-01", "Q") == "3T26"
    assert f.fmt_data("2026-12-21", "D") == "21/12/26"
    assert f.fmt_data("2026-12-21", "W") == "21/12/26"
    assert f.fmt_data("2026-01-01", "A") == "2026"


def test_eixo_coerente_com_o_formato():
    fator, kw = f.eixo("moeda_brl", 1e6, valores=[7_466_155, 7_000_000])  # R$ milhões -> tri
    assert fator == pytest.approx(1e-6) and kw["ticksuffix"] == " tri" and kw["tickprefix"] == "R$ "
    fator, kw = f.eixo("moeda_usd", 1, valores=[-3e9, 7.6e9])
    assert fator == pytest.approx(1e-9) and kw["ticksuffix"] == " bi"
    assert f.eixo("pct")[1]["ticksuffix"] == "%"
    assert f.eixo("pontos")[1]["ticksuffix"] == " pts"
    assert f.eixo("bp", bp_de_pct=True)[0] == 100.0
    assert f.eixo("cambio_4c")[1]["tickformat"] == ",.4f"
