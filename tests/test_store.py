from datetime import date, datetime

import pandas as pd

from dadosmercadoestr import catalog, quality, runner
from dadosmercadoestr.store import Store


def frame(*rows):
    return pd.DataFrame(
        {"date": pd.to_datetime([d for d, _ in rows]), "value": [v for _, v in rows]}
    )


def indicator(id_="x", freq="M", codigo="1"):
    return catalog.Indicator(id_, "X", "BRA", "sgs", codigo, freq, "%", "nivel", True, "ok")


def test_vintage_only_when_value_changes():
    with Store(":memory:") as s:
        first = frame(("2026-01-01", 1.0), ("2026-02-01", 2.0))
        assert s.upsert("x", first, "sgs", datetime(2026, 3, 1)) == 2
        assert s.upsert("x", first, "sgs", datetime(2026, 3, 2)) == 0
        revised = frame(("2026-02-01", 2.5), ("2026-03-01", 3.0))
        assert s.upsert("x", revised, "sgs", datetime(2026, 4, 1)) == 2
        assert s.latest("x")["value"].tolist() == [1.0, 2.5, 3.0]


def test_incremental_start():
    with Store(":memory:") as s:
        assert s.start_for("x", "M") == date(2000, 1, 1)
        s.upsert("x", frame(("2026-06-01", 1.0)), "sgs")
        assert s.start_for("x", "M") == date(2026, 3, 3)
        assert s.start_for("x", "Q") == date(2024, 6, 1)


def test_export_and_restore_keep_vintages(tmp_path):
    with Store(":memory:") as s:
        s.upsert("x", frame(("2026-01-01", 1.0)), "sgs", datetime(2026, 2, 1))
        s.upsert("x", frame(("2026-01-01", 1.1)), "sgs", datetime(2026, 3, 1))
        s.export("x", tmp_path, "parquet", vintages=True)
        assert len(pd.read_csv(s.export("x", tmp_path, "csv"))) == 1
    with Store(":memory:") as other:
        assert other.restore("x", tmp_path) == 2
        assert other.latest("x")["value"].tolist() == [1.1]


def test_batch_survives_failing_series(monkeypatch, tmp_path):
    def fake(fonte):
        def fetch(codigo, start, end):
            if codigo == "boom":
                raise RuntimeError("falhou api_key=segredo")
            return frame(("2026-01-01", 1.0))

        return fetch

    monkeypatch.setattr(runner, "get_collector", fake)
    with Store(":memory:") as s:
        items = [indicator("a", codigo="boom"), indicator("b")]
        result = runner.update(items, s, tmp_path)
    assert result.ok == ["b"]
    assert "segredo" not in result.failed["a"]


def test_quality_flags(tmp_path):
    months = pd.date_range("2022-01-01", periods=120, freq="MS")
    values = [float(i % 3) for i in range(120)]
    values[30] = 500.12345
    df = pd.DataFrame({"date": months, "value": values}).drop(index=10)
    rows = quality.check_series(indicator(), df, today=date(2032, 6, 1))
    assert {r["check"] for r in rows} == {"stale", "gap", "outlier"}
    assert any(r["value"] == 500.123 for r in rows)


def test_export_only_rewrites_when_rows_change(tmp_path):
    with Store(":memory:") as s:
        s.upsert("x", frame(("2026-01-01", 1.0)), "sgs", datetime(2026, 2, 1))
        path = s.export("x", tmp_path, vintages=True)
        stamp = path.stat().st_mtime_ns
        s.export("x", tmp_path, vintages=True)
        assert path.stat().st_mtime_ns == stamp
        s.upsert("x", frame(("2026-01-01", 2.0)), "sgs", datetime(2026, 3, 1))
        s.export("x", tmp_path, vintages=True)
        with Store(":memory:") as other:
            assert other.restore("x", tmp_path) == 2
