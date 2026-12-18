from datetime import date

import pandas as pd
import pytest

from dadosmercadoestr import catalog, derived, quality, runner
from dadosmercadoestr.store import Store


def frame(dates, values):
    return pd.DataFrame({"date": pd.to_datetime(dates), "value": values})


def real(*ids):
    by_id = {i.id: i for i in catalog.load()}
    return [by_id[i] for i in ids]


def entry(id_, **extra):
    base = dict(id=id_, nome="X", bloco="BRA", fonte="derivada", frequencia="M",
                unidade="%", transformacao="nivel", icaap=True, status="ok")
    return {**base, **extra}


def test_monthly_mean_skips_current_month():
    ptax = frame(["2026-01-02", "2026-01-05", "2026-02-02", "2026-03-02"], [5.0, 6.0, 4.0, 9.0])
    out = derived.evaluate("media_mensal(ptax)", {"ptax": ptax}, date(2026, 3, 10))
    assert out["date"].tolist() == [pd.Timestamp("2026-01-01"), pd.Timestamp("2026-02-01")]
    assert out["value"].tolist() == [5.5, 4.0]


def test_division_keeps_common_dates_only():
    frames = {
        "a": frame(["2026-01-01", "2026-02-01"], [10.0, 20.0]),
        "b": frame(["2026-02-01", "2026-03-01"], [4.0, 5.0]),
    }
    assert derived.evaluate("a / b", frames)["value"].tolist() == [5.0]


@pytest.mark.parametrize("expr", ["__import__('os')", "a.real", "a ** 2", "2 * 3", "a +"])
def test_rejects_unsupported_expressions(expr):
    with pytest.raises(ValueError):
        derived.refs(expr)


def test_catalog_validates_references_and_cycles():
    errors = catalog.validate([entry("a", derivada="b"), entry("b", derivada="a + nada")])
    assert any("nada" in e for e in errors)
    assert any("circular" in e for e in errors)


def test_update_computes_dependencies_in_order(monkeypatch, tmp_path):
    def fake(fonte):
        def fetch(codigo, start, end):
            value = 5.0 if codigo == "1" else 100.0  # 1 = PTAX
            return frame(["2026-01-01"], [value])

        return fetch

    monkeypatch.setattr(runner, "get_collector", fake)
    with Store(":memory:") as s:
        result = runner.update(real("ptax", "crb"), s, tmp_path, catalog=catalog.load())
        assert not result.failed
        assert s.latest("icbr_usd")["value"].tolist() == [20.0]
        assert s.latest("icbr_usd")["source"].tolist() == ["derivada"]
        log = s.run_log(last=True)
    assert log["indicator_id"].tolist() == ["ptax", "crb", "ptax_media_mensal", "icbr_usd"]


@pytest.mark.parametrize("original", ["primario_rs", "primario_pib"])
def test_surplus_sign_series(original, tmp_path):
    (ind,) = real(f"{original}_sup")
    assert ind.nota == "positivo = superávit"
    with Store(":memory:") as s:
        s.upsert(original, frame(["2026-01-01", "2026-02-01"], [3.0, -2.0]), "sgs")
        result = runner.update([ind], s, tmp_path, catalog=catalog.load())
        assert not result.failed
        assert s.latest(ind.id)["value"].tolist() == [-3.0, 2.0]


def walk(start, steps):
    values = [start]
    for step in steps:
        values.append(step(values[-1]))
    return pd.Series(values)


def test_outlier_levels_use_pct_change():
    # crescimento composto: diff cresce com o nível, pct_change fica estável
    steps = [lambda v, k=k: v * (1.05 + 0.01 * (k % 2)) for k in range(200)]
    values = walk(100.0, steps)
    assert not (quality.outlier_scores("pontos", values).abs() > 5).any()
    values.iloc[150:] *= 2
    z = quality.outlier_scores("pontos", values)
    assert z[z.abs() > 5].index.tolist() == [150]


def test_outlier_rates_use_diff_with_rolling_window():
    small = [lambda v, k=k: v + (0.01 if k % 2 else -0.009) for k in range(100)]
    large = [lambda v, k=k: v + (1.0 if k % 2 else -0.9) for k in range(100)]
    z = quality.outlier_scores("%", walk(10.0, small + large + small))
    hits = z[z.abs() > 5].index
    # só a mudança de regime é marcada: depois de 60 obs. o novo desvio é o normal
    assert len(hits) and hits.min() == 101 and hits.max() < 161


def test_historical_series_is_not_stale():
    (ind,) = real("embi_br")
    assert ind.status == "historico"
    rows = quality.check_series(ind, frame(["2024-07-30"], [200.0]), date(2026, 12, 18))
    assert not [r for r in rows if r["check"] == "stale"]
