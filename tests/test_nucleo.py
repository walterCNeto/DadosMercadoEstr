"""`nucleo.gerar` (puro, sobre DataFrames dos parquets) reproduz a saída da CLI."""

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from dadosmercadoestr.cenarios import base, nucleo
from dadosmercadoestr.cli import app

TOL = 1e-3


def _dados(raiz: Path) -> dict:
    return {p.stem: pd.read_parquet(p) for p in (raiz / "data" / "export").glob("*.parquet")}


@pytest.fixture
def raiz(raiz_sintetica, tmp_path, monkeypatch):
    destino = tmp_path / "raiz"
    shutil.copytree(raiz_sintetica, destino)
    monkeypatch.setenv("DME_HOME", str(destino))
    return destino


@pytest.mark.parametrize("args, kwargs", [
    ([], {}),
    (["--episodio", "gfc_2008", "--severidade", "1.5"], {"episodio": "gfc_2008", "severidade": 1.5}),
    (["--no-trava", "--episodio", "covid_2020"], {"episodio": "covid_2020", "trava": False}),
])
def test_gerar_puro_reproduz_a_cli(raiz, args, kwargs):
    out = CliRunner().invoke(app, ["cenarios", "gerar", *args])
    assert out.exit_code == 0, out.output
    csv = next((raiz / "cenarios" / "output").glob("cenarios_*.csv"))
    cli = pd.read_csv(csv, encoding="utf-8-sig")

    res = nucleo.gerar(_dados(raiz), **kwargs)
    assert list(res.tabela["indicador"]) == list(cli["indicador"])
    colunas = [f"{a}_{c}" for a in base.ANOS for c in ("base", "estresse")]
    esperado = cli[colunas].to_numpy(float)
    obtido = res.tabela[colunas].to_numpy(float)
    assert np.array_equal(np.isnan(esperado), np.isnan(obtido))
    assert np.allclose(obtido, esperado, atol=TOL, equal_nan=True)
    assert res.episodio.id == kwargs.get("episodio", "recessao_2014")
    assert set(res.estresses) == {"confianca_2001", "gfc_2008", "recessao_2014", "covid_2020"}
    assert list(res.sensibilidade["episodio"])[0] == "base"


def test_gerar_aceita_dados_sem_vintage_e_serie(raiz):
    dados = _dados(raiz)
    puro = nucleo.gerar(dados)
    sem = {k: v[["date", "value"]] for k, v in dados.items()}
    series = {k: nucleo.ultima_versao(v) for k, v in dados.items()}
    for alt in (nucleo.gerar(sem), nucleo.gerar(series)):
        pd.testing.assert_frame_equal(alt.tabela, puro.tabela)


def test_gerar_usa_a_ultima_vintage(raiz):
    dados = _dados(raiz)
    ipca = dados["ipca"]
    assert ipca.groupby("date").size().max() > 1  # o sintético tem revisões
    ultima = nucleo.ultima_versao(ipca)
    assert ultima.index.is_unique
    revisado = ipca.sort_values("vintage_ts").groupby("date").tail(1).sort_values("date")
    assert np.allclose(ultima.to_numpy(), revisado["value"].to_numpy())


def test_episodio_desconhecido(raiz):
    with pytest.raises(ValueError, match="episódio desconhecido"):
        nucleo.gerar(_dados(raiz), episodio="nao_existe")


def test_nucleo_nao_importa_duckdb_nem_matplotlib():
    codigo = ("import sys; from dadosmercadoestr.cenarios import nucleo; "
              "assert not {'duckdb', 'matplotlib'} & set(sys.modules), "
              "{'duckdb', 'matplotlib'} & set(sys.modules)")
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
