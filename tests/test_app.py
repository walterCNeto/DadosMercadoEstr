"""App Streamlit: cada página carrega com dados sintéticos (streamlit.testing.AppTest)."""

import shutil
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
from streamlit.testing.v1 import AppTest  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
APP = REPO / "app"
sys.path.insert(0, str(APP))

from dadosmercadoestr import catalog, exportacao  # noqa: E402
from dadosmercadoestr.cenarios import nucleo  # noqa: E402

import comum  # noqa: E402
import formatos  # noqa: E402

TIMEOUT = 180


def _pagina(nome: str) -> AppTest:
    return AppTest.from_file(str(APP / nome), default_timeout=TIMEOUT)


def _sem_excecao(at: AppTest) -> AppTest:
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(scope="module")
def raiz_app(raiz_sintetica, tmp_path_factory):
    """Raiz sintética com os exports do CI (cenários, run_log e qualidade)."""
    raiz = tmp_path_factory.mktemp("app") / "raiz"
    shutil.copytree(raiz_sintetica, raiz)
    export = raiz / "data" / "export"
    dados = {p.stem: pd.read_parquet(p) for p in export.glob("*.parquet")}
    exportacao.exportar_cenarios(nucleo.gerar(dados), export / "cenarios")
    run_log = pd.DataFrame({
        "run_ts": pd.Timestamp("2026-12-18 12:30"), "indicator_id": ["ipca", "ptax", "vix"],
        "status": ["ok", "falha", "vazio"], "n_novas": [3, 0, 0],
        "erro": [None, "timeout na fonte", None], "duracao_s": [0.5, 3.0, 0.2]})
    quali = pd.DataFrame({
        "indicator_id": ["ptax", "ipca", "vix", "selic_diaria"],
        "status": ["ok", "ok", "ok", "ok"], "check": ["stale", "outlier", "gap", "sem_dados"],
        "date": ["2026-01-02", "2026-03-01", "2026-02-01", None], "value": [5.1, 9.9, 20.0, None],
        "detail": ["350 dias (limite 10)", "z=6.200", "60 dias desde 2025-12-01", ""]})
    exportacao.exportar_status(run_log, quali, export)
    return raiz


@pytest.fixture
def com_dados(raiz_app, monkeypatch):
    monkeypatch.setenv("DME_HOME", str(raiz_app))
    return raiz_app


@pytest.fixture
def sem_dados(tmp_path, monkeypatch):
    """Raiz com o catálogo, mas sem nenhum parquet (CI ainda não rodou)."""
    raiz = tmp_path / "vazia"
    shutil.copytree(REPO / "catalog", raiz / "catalog")
    shutil.copytree(REPO / "cenarios", raiz / "cenarios", ignore=shutil.ignore_patterns("output"))
    monkeypatch.setenv("DME_HOME", str(raiz))
    return raiz


# ---------------------------------------------------------------- formatação e cartões
def test_formatacao_pt_br():
    assert comum.num(1234567.8912) == "1.234.567,891"
    assert comum.num(-0.5) == "-0,500" and comum.num(2, 3, True) == "+2,000"
    assert comum.num(float("nan")) == "—" and comum.num(None) == "—"
    assert comum.fmt_data("2026-03-15") == "15/03/26"
    assert comum.fmt_data("2026-03-01", "M") == "mar/26"
    assert comum.fmt_data("2026-04-01", "Q") == "2T26"


def _ind(formato, adverso="", freq="M", escala=1.0, bp_de_pct=False):
    return catalog.Indicator("x", "X", "BRA", "sgs", "1", freq, "u", "nivel", False, "ok", adverso=adverso,
                             formato=formato, escala_origem=escala, bp_de_pct=bp_de_pct)


def test_variacoes_e_frescor():
    idx = pd.date_range("2024-01-01", "2026-06-01", freq="MS")
    s = pd.Series(np.arange(len(idx), dtype=float) + 100, index=idx)
    assert comum.variacao(s, _ind("indice"), 1)[0] == "+0,8%"              # 129/128
    assert comum.variacao(s, _ind("pct"), 12)[0] == "+12,00 p.p."
    assert comum.variacao(s, _ind("pct", freq="Q"), 1) == ("n/d", None)    # Δ mês não existe p/ trimestral
    cruza = s - 110                                                        # tem negativos: diferença
    assert comum.variacao(cruza, _ind("moeda_brl", escala=1e6), 1)[0] == "+R$ 1,0 mi"
    curta = s.iloc[-3:]
    assert comum.variacao(curta, _ind("pct"), 12) == ("n/d", None)         # sem referência
    hoje = date(2026, 7, 1)
    assert comum.frescor("M", pd.Timestamp("2026-06-01"), "ok", hoje)[0] == "verde"      # 30 d
    assert comum.frescor("M", pd.Timestamp("2026-03-15"), "ok", hoje)[0] == "amarelo"    # 108 d
    assert comum.frescor("M", pd.Timestamp("2026-01-01"), "ok", hoje)[0] == "vermelho"   # 181 d
    assert comum.frescor("M", pd.Timestamp("2020-01-01"), "historico", hoje)[0] == "cinza"
    assert comum.sparkline(s).startswith("<svg") and comum.sparkline(s.iloc[:1]) == ""


# ---------------------------------------------------------------- páginas com dados
def test_entrada_carrega_o_painel(com_dados):
    at = _sem_excecao(_pagina("streamlit_app.py").run())
    assert at.title[0].value == "Painel"


def test_painel(com_dados):
    at = _sem_excecao(_pagina("pages/painel.py").run())
    assert [m.label for m in at.metric] == ["Em dia", "Atenção", "Atrasadas", "Encerradas"]
    assert len(at.tabs) == 2
    grades = [m.value for m in at.markdown if 'class="grade"' in m.value]
    assert len(grades) == 2  # BRA e EXT
    html = "".join(grades)
    assert html.count('class="cartao"') >= 30 and "<svg" in html and "Δ 12m" in html
    assert "p.p." in html and ("▲" in html or "▼" in html) and "tri" in html and "/26" in html
    assert "focus_" not in html and "Focus" not in html
    assert sum(int(m.value) for m in at.metric) == html.count('class="cartao"')


def test_serie(com_dados):
    at = _sem_excecao(_pagina("pages/serie.py").run())
    assert len(at.get("plotly_chart")) == 1
    assert at.multiselect[0].value == ["ipca"]
    assert [t.label for t in at.toggle] == ["Mostrar vintages (revisões)"]  # ipca tem revisões
    # duas séries de unidades diferentes: dois seletores de eixo; a segunda vai para o direito
    at.multiselect[0].set_value(["ipca", "ptax"]).run()
    _sem_excecao(at)
    assert [r.value for r in at.radio if r.label.endswith("(ptax)")] == ["Direito"]
    fig = at.get("plotly_chart")[0].proto.spec
    assert '"yaxis2"' in fig
    # vintages ligadas: tabela de revisões e CSV com vintages
    at.toggle[0].set_value(True).run()
    _sem_excecao(at)
    assert any("Revisões no período" in m.value for m in at.markdown)
    assert len(at.dataframe) == 1
    assert len(at.get("download_button")) == 1
    # período personalizado
    at.radio[-1].set_value("Personalizado").run()
    _sem_excecao(at)


def test_serie_limita_a_quatro(com_dados):
    at = _pagina("pages/serie.py").run()
    assert at.multiselect[0].proto.max_selections == 4


def test_focus(com_dados):
    at = _sem_excecao(_pagina("pages/focus.py").run())
    assert len(at.get("plotly_chart")) == 4
    assert at.multiselect[0].value == [2027, 2028, 2029]
    fig = at.get("plotly_chart")[0].proto.spec
    assert fig.count('"name":"2027"') == 1 and fig.count('"name":"2029"') == 1
    at.radio[0].set_value("Mediana Top 5").run()
    _sem_excecao(at)
    assert len(at.get("plotly_chart")) == 4
    at.select_slider[0].set_value("Tudo").run()
    _sem_excecao(at)


def test_cenarios_igual_ao_nucleo_e_responde_aos_controles(com_dados):
    at = _sem_excecao(_pagina("pages/cenarios.py").run())
    assert not at.error
    assert [t.label for t in at.tabs] == ["Base × estresse", "Sensibilidade", "Premissas e metadados"]
    assert at.selectbox[0].value == "recessao_2014" and at.slider[0].value == 1.0
    assert (at.slider[0].min, at.slider[0].max) == (0.5, 2.0)
    tabela = at.dataframe[0].value
    dados = {p.stem: pd.read_parquet(p) for p in (com_dados / "data" / "export").glob("*.parquet")}
    esperado = nucleo.gerar(dados).tabela
    assert list(tabela.columns[:2]) == ["Indicador", "Unidade"]
    assert list(tabela.columns[2:5]) == ["2027 base", "2027 estresse", "Δ 2027"]
    cat = comum.por_id(str(com_dados))
    for i, linha in esperado.reset_index(drop=True).iterrows():
        ind = cat[linha["indicador"]]
        for a in (2027, 2028, 2029):
            b_, e_ = linha[f"{a}_base"], linha[f"{a}_estresse"]
            assert tabela[f"{a} base"][i] == comum.fmt_ind(ind, b_)
            assert tabela[f"{a} estresse"][i] == comum.fmt_ind(ind, e_)
            if pd.isna(e_) or pd.isna(b_):
                assert tabela[f"Δ {a}"][i] == "—"
    pib = esperado.reset_index(drop=True).query("indicador == 'pib_real_aa'").index[0]
    assert tabela["Δ 2027"][pib].endswith(" p.p.") and tabela["2027 base"][pib].endswith("%")
    assert len(at.get("plotly_chart")) == 2  # figura base × estresse e barras da sensibilidade
    assert len(at.dataframe) == 3  # tabela, sensibilidade, satélites
    assert len(at.dataframe[1].value) == 5  # base + 4 episódios

    # severidade 2,0 e outro episódio mudam o estresse, nunca a base
    at.slider[0].set_value(2.0).run()
    at.selectbox[0].set_value("gfc_2008").run()
    _sem_excecao(at)
    t2 = at.dataframe[0].value
    assert list(t2["2027 base"]) == list(tabela["2027 base"])
    assert list(t2["Δ 2029"]) != list(tabela["Δ 2029"])
    assert list(t2["2029 estresse"]) != list(tabela["2029 estresse"])
    sens = at.dataframe[1].value
    assert list(sens["Escolhido"]).count("sim") == 1 and sens.set_index("Episódio").loc["gfc_2008", "Escolhido"] == "sim"


def test_cenarios_premissas(com_dados):
    at = _sem_excecao(_pagina("pages/cenarios.py").run())
    campos = at.table[0].value.index
    assert "severidade" in campos and "trava de adversidade" in campos
    assert any("Última exportação do CI" in c.value for c in at.caption)


def test_qualidade(com_dados):
    at = _sem_excecao(_pagina("pages/qualidade.py").run())
    assert [m.value for m in at.metric] == ["3", "1", "1", "1", "0", "3"]
    erros = at.dataframe[0].value
    assert set(erros["Status"]) == {"falha", "vazio"} and "timeout na fonte" in set(erros["Erro"])
    assert len(at.dataframe) >= 3  # problemas, atraso, outliers (+ run_log e lacunas nos expanders)
    atraso = next(d.value for d in at.dataframe if "Última data" in d.value.columns)
    assert any("ptax" in s for s in atraso["Série"])


# ---------------------------------------------------------------- sem dados (CI ainda não rodou)
@pytest.mark.parametrize("pagina", ["painel", "serie", "focus", "qualidade"])
def test_paginas_sem_dados_nao_quebram(sem_dados, pagina):
    at = _sem_excecao(_pagina(f"pages/{pagina}.py").run())
    assert at.info or pagina == "painel"


def test_cenarios_sem_dados_avisa(sem_dados):
    at = _sem_excecao(_pagina("pages/cenarios.py").run())
    assert at.error and "Sem dados em data/export" in at.error[0].value


def test_cartao_formatado_e_adverso(com_dados):
    cat = comum.por_id(str(com_dados))
    idx = pd.date_range("2025-06-01", "2026-06-01", freq="MS")
    s = pd.Series(np.linspace(10.0, 11.0, len(idx)), index=idx)
    html = comum.cartao(cat["inad_pf_livres"], s, date(2026, 7, 1))  # inadimplência (alta = adverso) subindo
    assert "11,00%" in html and "jun/26" in html and "▲ +0,08 p.p." in html and formatos.VERMELHO in html
    html = comum.cartao(cat["pim"], s, date(2026, 7, 1))             # PIM (baixa = adverso) subindo: favorável
    assert "▲ +" in html and formatos.VERDE in html and "11,0" in html
    html = comum.cartao(cat["credito_total"], s * 1e6, date(2026, 7, 1))
    assert "tri" in html



@pytest.mark.parametrize("pagina", ["painel", "serie", "focus", "cenarios", "qualidade"])
def test_titulos_de_paineis_ancorados_no_proprio_dominio(com_dados, pagina, monkeypatch):
    """Figuras com subplots: cada título aponta para o domain do seu painel (pares xref/yref distintos)."""
    import streamlit as st
    figuras = []
    original = st.plotly_chart
    monkeypatch.setattr(st, "plotly_chart", lambda fig, *a, **k: (figuras.append(fig), original(fig, *a, **k))[1])
    _sem_excecao(_pagina(f"pages/{pagina}.py").run())
    assert figuras or pagina in ("painel", "focus", "qualidade")  # cenarios e serie sempre desenham
    for fig in figuras:
        if not any(k.startswith("xaxis") and k != "xaxis" for k in fig.layout.to_plotly_json()):
            continue  # sem subplots
        anns = [a for a in fig.layout.annotations if a.text]
        assert anns, "figura com subplots sem títulos"
        for n, a in enumerate(anns, start=1):
            assert a.xref == f"x{n if n > 1 else ''} domain"
            assert a.yref == f"y{n if n > 1 else ''} domain"
            assert (a.x, a.y) == (0, 1.08) and a.xanchor == "left"
        refs = {(a.xref, a.yref) for a in anns}
        assert len(refs) == len(anns)  # um painel por título, sem sobreposição
        comum.verifica_geometria(fig)  # caixas em px: títulos × legenda × ticks × domains
