"""Monta a tabela ICAAP e grava xlsx, csv, satélites e figura."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from .. import catalog, config
from . import base, dados, estresse, satelites

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUNAS_VALOR = [f"{a}_{c}" for a in base.ANOS for c in ("base", "estresse")]
COLUNAS_TELA = ["indicador", *COLUNAS_VALOR]
# alta é o sentido adverso: avisar se o estresse ficar abaixo da base
ADVERSO_PARA_CIMA = {"desemprego", "inad_pf_livres", "inad_pj_livres", "inad_total_livres"}
FIGURA = [
    ("pib_real_aa", "PIB real (% a.a.)"),
    ("ipca", "IPCA (% no ano)"),
    ("selic_meta", "Selic, fim de ano (% a.a.)"),
    ("ptax", r"Câmbio, fim de ano (R\$/US\$)"),
    ("desemprego", "Desemprego, média (%)"),
    ("inad_pf_livres", "Inadimplência PF livres (%)"),
    ("inad_pj_livres", "Inadimplência PJ livres (%)"),
]


@dataclass
class Resultado:
    tabela: pd.DataFrame
    episodio: estresse.Episodio
    avaliacao: pd.DataFrame
    arquivos: list


def pasta_saida() -> Path:
    return config.root() / "cenarios" / "output"


def _anos(mascara) -> str:
    return ", ".join(str(a) for a, m in zip(base.ANOS, mascara) if m)


def montar(catalogo, series, cen: base.Base, episodios, severidade=1.0, escolhido=None):
    """(tabela, episódio, avaliação da âncora PIB)."""
    avaliacao = estresse.avaliar_ancora(
        series[estresse.ANCORA], cen.valores.loc[estresse.ANCORA].to_numpy(),
        episodios, severidade,
    )
    escolhido = escolhido or estresse.pior_episodio(avaliacao)
    por_id = {e.id: e for e in episodios}
    if escolhido not in por_id:
        raise ValueError(f"episódio desconhecido: {escolhido} (opções: {', '.join(por_id)})")
    ep = por_id[escolhido]

    linhas = []
    for ind in (i for i in catalogo if i.icaap):
        s = series[ind.id]
        tipo = base.tipo_choque(ind, s)
        ch, n_pre = estresse.choque(s, ind.agregacao_anual, ind.frequencia, tipo, ep)
        b = cen.valores.loc[ind.id].to_numpy(float)
        e = estresse.aplicar(b, ch, tipo, severidade)

        avisos = []
        if np.isnan(b).any():
            avisos.append(f"SEM BASE: {_anos(np.isnan(b))}")
        if np.isnan(ch).any():
            avisos.append(f"SEM DADO no episódio: {_anos(np.isnan(ch))}")
        if 0 < n_pre < estresse.N_ANOS:
            avisos.append(f"tendência pré-episódio com {n_pre} de {estresse.N_ANOS} anos")
        if ind.id in ADVERSO_PARA_CIMA and (e < b).any():
            avisos.append(f"estresse ABAIXO da base: {_anos(e < b)}")
        if ind.unidade.startswith("%") and (s >= 0).all() and (e < 0).any():
            avisos.append(f"estresse negativo: {_anos(e < 0)}")

        linha = {"indicador": ind.id, "nome": ind.nome, "unidade": ind.unidade,
                 "agregacao": ind.agregacao_anual}
        for ano, vb, ve in zip(base.ANOS, b, e):
            linha[f"{ano}_base"], linha[f"{ano}_estresse"] = vb, ve
        linha.update(
            choque=tipo, origem_base=cen.origem[ind.id], nota_base=cen.nota[ind.id],
            sinalizacao="; ".join(avisos),
        )
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela[COLUNAS_VALOR] = tabela[COLUNAS_VALOR].astype(float).round(3)
    return tabela, ep, avaliacao


def _metadados(cen, vintage, ep, avaliacao, severidade, informado) -> pd.DataFrame:
    itens = [
        ("gerado em", date.today().isoformat()),
        ("data do Focus", f"{cen.data_focus:%Y-%m-%d}"),
        ("vintage mais recente dos dados", str(vintage)),
        ("episódio", f"{ep.id}: {ep.nome}"),
        ("janela", f"{ep.inicio:%Y-%m} a {ep.fim:%Y-%m}"),
        ("escolha", "informado por --episodio" if informado else "menor PIB acumulado em 3 anos"),
        ("severidade", severidade),
    ]
    for key, r in avaliacao.iterrows():
        itens.append(
            (f"PIB acumulado sobre a base, {key}",
             f"{r['pib_acum_estresse']:.3f}% (choques somados {r['choque_acum_pp']:.3f} pp; "
             f"{int(r['anos_pre'])} ano(s) pré)")
        )
    return pd.DataFrame(itens, columns=["campo", "valor"])


def gravar_xlsx(caminho: Path, tabela, metadados, equacoes) -> None:
    with pd.ExcelWriter(caminho, engine="openpyxl") as xls:
        tabela.to_excel(xls, sheet_name="cenarios", index=False, na_rep="NaN")
        metadados.to_excel(xls, sheet_name="metadados", index=False)
        equacoes.to_excel(xls, sheet_name="satelites", index=False, na_rep="")
        aba = xls.sheets["cenarios"]
        aba.freeze_panes = "B2"
        for col in aba.iter_cols():
            nome = col[0].value
            if nome in COLUNAS_VALOR:
                for cel in col[1:]:
                    cel.number_format = "0.000"
            aba.column_dimensions[col[0].column_letter].width = (
                16 if nome in COLUNAS_VALOR else 26
            )
        xls.sheets["metadados"].column_dimensions["A"].width = 46
        xls.sheets["metadados"].column_dimensions["B"].width = 70


def figura(caminho: Path, tabela, historico: pd.DataFrame, titulo: str) -> None:
    """`historico`: id × ano, terminando no ano corrente (estimado)."""
    linhas = tabela.set_index("indicador")
    fig, eixos = plt.subplots(4, 2, figsize=(10, 12), sharex=True)
    for ax, (key, rotulo) in zip(eixos.flat, FIGURA):
        h = historico.loc[key]
        ax.plot(h.index, h.to_numpy(), color="0.55", lw=2, label="histórico (último = estimativa)")
        ligacao = [h.index[-1], *base.ANOS]
        for cenario, estilo, marca in (("base", "-", "o"), ("estresse", "--", "s")):
            v = [h.iloc[-1], *(linhas.at[key, f"{a}_{cenario}"] for a in base.ANOS)]
            ax.plot(ligacao, v, color="black", lw=2, ls=estilo, marker=marca, ms=5,
                    markevery=slice(1, None), label=cenario)
        ax.set_title(rotulo, fontsize=10, loc="left")
        ax.grid(axis="y", color="0.9", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8, labelbottom=True)
        ax.set_xticks([*h.index, *base.ANOS])
        ax.set_xticklabels([str(a)[2:] for a in [*h.index, *base.ANOS]])
    sobra = eixos.flat[len(FIGURA)]
    sobra.axis("off")
    sobra.legend(*eixos.flat[0].get_legend_handles_labels(), loc="center", frameon=False)
    fig.suptitle(titulo, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=150)
    plt.close(fig)


def gerar(severidade: float = 1.0, episodio: str | None = None, pasta: Path | None = None) -> Resultado:
    pasta = pasta or pasta_saida()
    catalogo = catalog.load()
    por_id = {i.id: i for i in catalogo}
    series, vintage = dados.carregar(base.ids_necessarios(catalogo))
    cen = base.construir(catalogo, series)
    tabela, ep, avaliacao = montar(
        catalogo, series, cen, estresse.carregar_episodios(), severidade, episodio
    )

    corrente = base.ANOS[0] - 1
    historico = pd.DataFrame(
        {
            key: dados.anual(series[key], por_id[key].agregacao_anual,
                             por_id[key].frequencia, range(2019, corrente))
            for key, _ in FIGURA
        }
    ).T
    historico[corrente] = cen.corrente.loc[historico.index]

    pasta.mkdir(parents=True, exist_ok=True)
    stem = pasta / f"cenarios_{date.today():%Y%m%d}"
    xlsx, csv, png = (stem.with_suffix(x) for x in (".xlsx", ".csv", ".png"))
    meta = _metadados(cen, vintage, ep, avaliacao, severidade, episodio is not None)
    gravar_xlsx(xlsx, tabela, meta, cen.satelites)
    tabela.to_csv(csv, index=False, encoding="utf-8-sig", float_format="%.3f", na_rep="NaN")
    sat = satelites.salvar(cen.satelites, pasta)
    figura(png, tabela, historico, f"Base e estresse ({ep.nome}, severidade {severidade:g})")
    return Resultado(tabela, ep, avaliacao, [xlsx, csv, sat, png])
