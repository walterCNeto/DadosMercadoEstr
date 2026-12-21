import json
import shutil
from datetime import datetime

import pandas as pd
import pytest
from typer.testing import CliRunner

from dadosmercadoestr import config, exportacao, quality
from dadosmercadoestr.cenarios import nucleo
from dadosmercadoestr.cli import app
from dadosmercadoestr.store import Store


def test_parquet_so_grava_se_mudou(tmp_path):
    df = pd.DataFrame({"a": [1.0, float("nan")], "b": ["x", "y"]})
    p = tmp_path / "sub" / "t.parquet"
    assert exportacao.gravar_parquet_se_mudou(df, p) is True
    antes = p.stat().st_mtime_ns
    assert exportacao.gravar_parquet_se_mudou(df.copy(), p) is False  # NaN == NaN
    assert p.stat().st_mtime_ns == antes
    df.loc[0, "a"] = 2.0
    assert exportacao.gravar_parquet_se_mudou(df, p) is True
    df["c"] = 1  # coluna nova
    assert exportacao.gravar_parquet_se_mudou(df, p) is True


def test_json_ignora_gerado_em(tmp_path):
    p = tmp_path / "m.json"
    obj = {"gerado_em": "2026-12-01", "x": float("nan"),
           "campos": [{"campo": "gerado em", "valor": "2026-12-01"}, {"campo": "k", "valor": 1}]}
    assert exportacao.gravar_json_se_mudou(obj, p) is True
    assert json.loads(p.read_text(encoding="utf-8"))["x"] is None  # NaN vira null
    outro_dia = {**obj, "gerado_em": "2026-12-02",
                 "campos": [{"campo": "gerado em", "valor": "2026-12-02"}, obj["campos"][1]]}
    assert exportacao.gravar_json_se_mudou(outro_dia, p) is False
    assert json.loads(p.read_text(encoding="utf-8"))["gerado_em"] == "2026-12-01"
    assert exportacao.gravar_json_se_mudou({**outro_dia, "x": 1}, p) is True


def test_exportar_cenarios(raiz_sintetica, tmp_path):
    dados = {p.stem: pd.read_parquet(p) for p in (raiz_sintetica / "data" / "export").glob("*.parquet")}
    res = nucleo.gerar(dados)
    pasta = tmp_path / "cenarios"
    assert exportacao.exportar_cenarios(res, pasta) == {
        "cenarios_latest.parquet": True, "metadados_latest.json": True,
        "episodios_latest.parquet": True}
    assert exportacao.exportar_cenarios(res, pasta) == {
        "cenarios_latest.parquet": False, "metadados_latest.json": False,
        "episodios_latest.parquet": False}
    lido = pd.read_parquet(pasta / "cenarios_latest.parquet")
    pd.testing.assert_frame_equal(lido, res.tabela.reset_index(drop=True), check_dtype=False)
    meta = json.loads((pasta / "metadados_latest.json").read_text(encoding="utf-8"))
    assert meta["episodio"]["id"] == "recessao_2014" and meta["anos"] == [2027, 2028, 2029]
    assert any(c["campo"] == "justificativa do episódio" for c in meta["campos"])
    assert meta["satelites"] and {"indicador", "r2"} <= set(meta["satelites"][0])
    assert len(pd.read_parquet(pasta / "episodios_latest.parquet")) == 5
    res2 = nucleo.gerar(dados, severidade=1.5)  # outra severidade: conteúdo muda
    assert exportacao.exportar_cenarios(res2, pasta)["cenarios_latest.parquet"] is True


def test_cli_export_status(tmp_path, monkeypatch):
    raiz = tmp_path / "raiz"
    shutil.copytree(config.root() / "catalog", raiz / "catalog")
    monkeypatch.setenv("DME_HOME", str(raiz))
    with Store(config.db_path()) as store:
        store.log_run(datetime(2026, 12, 1, 12), "ipca", "ok", 2, None, 0.5)
        store.log_run(datetime(2026, 12, 2, 12), "ipca", "ok", 1, None, 0.4)
        store.log_run(datetime(2026, 12, 2, 12), "ptax", "falha", 0, "timeout", 3.0)
    (raiz / "data" / "quality_report.csv").write_text(
        "indicator_id,status,check,date,value,detail\n"
        "ipca,ok,stale,2026-01-01,1.5,300 dias (limite 120)\n", encoding="utf-8")
    r = CliRunner().invoke(app, ["export-status"])
    assert r.exit_code == 0, r.output
    assert "run_log_latest.parquet: gravado" in r.output
    log = pd.read_parquet(raiz / "data" / "export" / "run_log_latest.parquet")
    assert list(log["indicator_id"]) == ["ipca", "ptax"]  # só a última rodada
    quali = pd.read_parquet(raiz / "data" / "export" / "quality_latest.parquet")
    assert list(quali.columns) == quality.COLUMNS and quali.loc[0, "check"] == "stale"
    r = CliRunner().invoke(app, ["export-status"])
    assert "run_log_latest.parquet: sem mudanças" in r.output
    assert "quality_latest.parquet: sem mudanças" in r.output
