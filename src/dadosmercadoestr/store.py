"""Armazenamento DuckDB com vintages."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import duckdb
import pandas as pd

# janela de revisão re-baixada a cada update incremental, por frequência
REVISION_DAYS = {"D": 30, "W": 90, "M": 90, "Q": 730, "A": 1095}
FIRST_DATE = date(2000, 1, 1)

_LATEST = """
    SELECT date, value, vintage_ts, source FROM observations
    WHERE indicator_id = $id
    QUALIFY row_number() OVER (PARTITION BY date ORDER BY vintage_ts DESC) = 1
"""


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = duckdb.connect(str(path))
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS observations (
                   indicator_id VARCHAR NOT NULL,
                   date DATE NOT NULL,
                   value DOUBLE NOT NULL,
                   vintage_ts TIMESTAMP NOT NULL,
                   source VARCHAR NOT NULL,
                   PRIMARY KEY (indicator_id, date, vintage_ts))"""
        )
        self.con.execute(
            """CREATE TABLE IF NOT EXISTS run_log (
                   run_ts TIMESTAMP NOT NULL,
                   indicator_id VARCHAR NOT NULL,
                   status VARCHAR NOT NULL,
                   n_novas INTEGER NOT NULL,
                   erro VARCHAR,
                   duracao_s DOUBLE NOT NULL)"""
        )

    def log_run(self, run_ts, indicator_id, status, n_novas, erro, duracao_s) -> None:
        self.con.execute(
            "INSERT INTO run_log VALUES (?, ?, ?, ?, ?, ?)",
            [run_ts, indicator_id, status, n_novas, erro, round(duracao_s, 3)],
        )

    def run_log(self, last: bool = False) -> pd.DataFrame:
        where = "WHERE run_ts = (SELECT max(run_ts) FROM run_log)" if last else ""
        return self.con.execute(
            f"SELECT * FROM run_log {where} ORDER BY run_ts, rowid"
        ).df()

    def close(self) -> None:
        self.con.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def last_date(self, indicator_id: str) -> date | None:
        return self.con.execute(
            "SELECT max(date) FROM observations WHERE indicator_id = ?",
            [indicator_id],
        ).fetchall()[0][0]

    def start_for(self, indicator_id: str, frequency: str) -> date:
        last = self.last_date(indicator_id)
        if last is None:
            return FIRST_DATE
        return last - timedelta(days=REVISION_DAYS[frequency])

    def upsert(
        self,
        indicator_id: str,
        df: pd.DataFrame,
        source: str,
        vintage_ts: datetime | None = None,
    ) -> int:
        """Grava só datas novas ou valores alterados. Retorna nº de linhas."""
        df = df[["date", "value"]].dropna().drop_duplicates("date", keep="last")
        if df.empty:
            return 0
        ts = vintage_ts or datetime.now(timezone.utc).replace(tzinfo=None)
        self.con.register("incoming", df)
        try:
            row = self.con.execute(
                f"""INSERT INTO observations
                    SELECT $id, CAST(n.date AS DATE), n.value, $ts, $source
                    FROM incoming n
                    LEFT JOIN ({_LATEST}) l ON l.date = CAST(n.date AS DATE)
                    WHERE l.value IS NULL
                       OR abs(n.value - l.value) > 1e-9 * greatest(1, abs(l.value))""",
                {"id": indicator_id, "ts": ts, "source": source},
            ).fetchall()[0]
        finally:
            self.con.unregister("incoming")
        return row[0]

    def latest(self, indicator_id: str) -> pd.DataFrame:
        return self.con.execute(_LATEST + " ORDER BY date", {"id": indicator_id}).df()

    def export(
        self, indicator_id: str, out_dir: Path, fmt: str = "parquet", vintages=False
    ) -> Path | None:
        if fmt not in ("parquet", "csv"):
            raise ValueError(f"formato não suportado: {fmt}")
        if self.last_date(indicator_id) is None:
            return None
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{indicator_id}.{fmt}"
        if vintages:
            query = (
                "SELECT date, value, vintage_ts, source FROM observations "
                "WHERE indicator_id = $id ORDER BY date, vintage_ts"
            )
        else:
            query = _LATEST + " ORDER BY date"
        # COPY não aceita parâmetros: escapa as aspas
        safe_id = indicator_id.replace("'", "''")
        query = query.replace("$id", f"'{safe_id}'")
        # mesmo conteúdo → não reescreve: os bytes do parquet variam entre
        # máquinas e gerariam commits sem mudança de dados
        if fmt == "parquet" and path.exists() and self._same_rows(query, path):
            return path
        opts = "FORMAT PARQUET" if fmt == "parquet" else "FORMAT CSV, HEADER"
        target = path.as_posix().replace("'", "''")
        self.con.execute(f"COPY ({query}) TO '{target}' ({opts})")
        return path

    def _same_rows(self, query: str, path: Path) -> bool:
        old = "SELECT * FROM read_parquet('{}')".format(
            path.as_posix().replace("'", "''")
        )
        try:
            return not self.con.execute(
                f"(({query}) EXCEPT ALL ({old})) UNION ALL (({old}) EXCEPT ALL ({query}))"
            ).fetchall()
        except duckdb.Error:  # colunas diferentes ou arquivo corrompido
            return False

    def restore(self, indicator_id: str, export_dir: Path) -> int:
        """Recarrega o histórico (com vintages) do parquet se o banco não o tem.

        É o que preserva as vintages em ambientes efêmeros como o CI.
        """
        path = export_dir / f"{indicator_id}.parquet"
        if self.last_date(indicator_id) is not None or not path.exists():
            return 0
        source = path.as_posix()
        cols = self.con.execute(
            "SELECT name FROM parquet_schema(?)", [source]
        ).fetchall()
        if "vintage_ts" not in {c[0] for c in cols}:
            return 0
        return self.con.execute(
            "INSERT INTO observations SELECT ?, date, value, vintage_ts, source "
            "FROM read_parquet(?)",
            [indicator_id, source],
        ).fetchall()[0][0]
