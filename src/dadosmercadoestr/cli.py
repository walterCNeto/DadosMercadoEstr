"""CLI `dme`."""

from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from dotenv import load_dotenv

from . import catalog, config, exportacao, log, quality, runner
from .store import Store

app = typer.Typer(add_completion=False, no_args_is_help=True)
cenarios_app = typer.Typer(no_args_is_help=True, help="Cenários base e estresse (ICAAP).")
app.add_typer(cenarios_app, name="cenarios")


@app.callback()
def main() -> None:
    """Coletor de dados macro abertos (ICAAP)."""
    load_dotenv(config.root() / ".env")
    log.setup()


def _select(all_: bool, id_: str | None, fonte: str | None):
    if sum([all_, id_ is not None, fonte is not None]) != 1:
        raise typer.BadParameter("informe exatamente um: --all, --id ou --fonte")
    items = catalog.load()
    if id_ is not None:
        items = [i for i in items if i.id == id_]
    if fonte is not None:
        items = [i for i in items if i.fonte == fonte]
    if not items:
        raise typer.BadParameter("nenhum indicador corresponde ao filtro")
    return items


@app.command()
def update(
    all_: bool = typer.Option(False, "--all"),
    id_: Optional[str] = typer.Option(None, "--id"),
    fonte: Optional[str] = typer.Option(None, "--fonte"),
    start: Optional[datetime] = typer.Option(None, help="força a data inicial"),
    strict: bool = typer.Option(False, help="código de saída 1 se alguma série falhar"),
) -> None:
    """Baixa as séries e grava novas vintages."""
    items = _select(all_, id_, fonte)
    with Store(config.db_path()) as store:
        result = runner.update(
            items,
            store,
            config.export_dir(),
            start.date() if start else None,
            catalog=catalog.load(),
        )
        quality.report(catalog.load(), store, config.data_dir() / "quality_report.csv")
    typer.echo(
        f"ok={len(result.ok)} falhas={len(result.failed)} linhas_novas={result.rows}"
    )
    for key, msg in result.failed.items():
        typer.echo(f"  {key}: {msg}")
    if result.failed and (strict or not result.ok):
        raise typer.Exit(1)


@app.command("log")
def show_log(
    last: bool = typer.Option(False, "--last", help="só a última rodada"),
    out: Optional[Path] = typer.Option(None, help="grava em CSV em vez de imprimir"),
) -> None:
    """Mostra o run_log das atualizações."""
    with Store(config.db_path()) as store:
        df = store.run_log(last)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, encoding="utf-8")
        typer.echo(f"{len(df)} linhas em {out}")
        return
    if df.empty:
        typer.echo("run_log vazio")
        return
    typer.echo(df.fillna({"erro": ""}).to_string(index=False))
    resumo = df["status"].value_counts().to_dict()
    typer.echo(f"{resumo} linhas_novas={df['n_novas'].sum()}")


@app.command("export-status")
def export_status() -> None:
    """Exporta run_log (última rodada) e qualidade para data/export (para o app)."""
    with Store(config.db_path()) as store:
        run_log = store.run_log(True)
        csv = config.data_dir() / "quality_report.csv"
        if csv.exists():
            qualidade = pd.read_csv(csv, dtype={"date": str, "detail": str})
        else:
            qualidade = quality.report(catalog.load(), store, csv)
    for nome, gravou in exportacao.exportar_status(run_log, qualidade, config.export_dir()).items():
        typer.echo(f"{nome}: {'gravado' if gravou else 'sem mudanças'}")
    if run_log.empty:
        typer.echo("run_log vazio: nada a exportar")


@app.command("validate-catalog")
def validate_catalog() -> None:
    """Valida catalog/indicators.yaml."""
    entries = catalog.load_raw()
    errors = catalog.validate(entries)
    for err in errors:
        typer.echo(err)
    if errors:
        raise typer.Exit(1)
    counts = {s: sum(e["status"] == s for e in entries) for s in sorted(catalog.STATUS)}
    typer.echo(f"catálogo válido: {len(entries)} indicadores {counts}")


@app.command()
def export(
    id_: Optional[str] = typer.Option(None, "--id"),
    all_: bool = typer.Option(False, "--all"),
    fmt: str = typer.Option("parquet", "--format", help="parquet|csv"),
    vintages: bool = typer.Option(False, help="inclui todas as vintages"),
) -> None:
    """Exporta para data/export."""
    if fmt not in ("parquet", "csv"):
        raise typer.BadParameter("use parquet ou csv")
    items = _select(all_, id_, None)
    with Store(config.db_path()) as store:
        for ind in items:
            path = store.export(ind.id, config.export_dir(), fmt, vintages)
            typer.echo(str(path) if path else f"sem dados: {ind.id}")


@cenarios_app.command("gerar")
def gerar_cenarios(
    severidade: float = typer.Option(1.0, min=0.0, help="multiplica os choques"),
    episodio: Optional[str] = typer.Option(None, help="padrão: episodio_icaap de cenarios/config.yaml"),
    trava: bool = typer.Option(
        True, "--trava/--no-trava",
        help="choque acumulado = o mais adverso já atingido no episódio (premissa conservadora)",
    ),
    exportar: bool = typer.Option(
        False, "--exportar",
        help="grava cenarios_latest.parquet, metadados_latest.json e episodios_latest.parquet "
             "em data/export/cenarios (só se o conteúdo mudou)",
    ),
) -> None:
    """Gera a tabela ICAAP, as satélites e a figura em cenarios/output."""
    from .cenarios import saida  # matplotlib só quando preciso

    try:
        res = saida.gerar(severidade, episodio, trava=trava)
    except ValueError as exc:
        typer.echo(f"erro: {exc}", err=True)
        raise typer.Exit(1)
    typer.echo(res.tabela[saida.COLUNAS_TELA].to_string(index=False, float_format="%.3f"))
    typer.echo(f"episódio: {res.episodio.id} (severidade {severidade}, trava {'ligada' if trava else 'desligada'})")
    fav = saida.lado_favoravel(res.tabela)
    typer.echo("estresse do lado favorável da base: " + ("nenhum" if fav.empty else ""))
    if not fav.empty:
        typer.echo(fav.to_string(index=False))
    typer.echo("\naba episodios (2029; PIB acumulado em 3 anos):")
    typer.echo(res.sensibilidade.drop(columns=["nome"]).to_string(
        index=False, float_format="%.3f", na_rep="NaN"))
    typer.echo("\nsatelites.csv:")
    typer.echo(saida.resumo_satelites(res.equacoes).to_string(index=False, float_format="%.3f"))
    typer.echo(f"\njuro implícito da DBGG = Selic média - s; s = {res.spread_divida:.3f} p.p.")
    typer.echo("satélites com R² < 0,30 (estresse por replay): " + (
        ", ".join(f"{k} ({r:.2f})" for k, r in res.estresse.por_replay) or "nenhum"))
    for caminho in res.arquivos:
        typer.echo(str(caminho))
    if exportar:
        pasta = config.export_dir() / "cenarios"
        for nome, gravou in exportacao.exportar_cenarios(res, pasta).items():
            typer.echo(f"{pasta / nome}: {'gravado' if gravou else 'sem mudanças'}")


@cenarios_app.command("listar-episodios")
def listar_episodios() -> None:
    """Mostra os episódios de cenarios/episodios.yaml."""
    from .cenarios import estresse

    for e in estresse.carregar_episodios():
        typer.echo(f"{e.id:<16} {e.inicio:%Y-%m} a {e.fim:%Y-%m}  {e.nome}")
