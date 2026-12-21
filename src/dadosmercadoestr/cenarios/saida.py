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
TOL = 1e-9
CDS, EMBI = "cds_5a", "embi_br"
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


def favoravel(adverso: str, base_, estresse_) -> np.ndarray:
    """Anos em que o estresse fica do lado favorável da base."""
    b, e = np.asarray(base_, float), np.asarray(estresse_, float)
    with np.errstate(invalid="ignore"):
        return (e < b - TOL) if adverso == "alta" else (e > b + TOL)


def montar(catalogo, series, cen: base.Base, episodios, severidade=1.0, escolhido=None,
           trava=True):
    """(tabela, episódio, avaliação da âncora PIB)."""
    icaap = [i for i in catalogo if i.icaap]
    faltam = [i.id for i in icaap if i.adverso not in ("alta", "baixa")]
    if faltam:
        raise ValueError(f"indicadores sem `adverso` no catálogo: {faltam}")
    por_id = {i.id: i for i in icaap}
    avaliacao = estresse.avaliar_ancora(
        series[estresse.ANCORA], cen.valores.loc[estresse.ANCORA].to_numpy(),
        episodios, severidade, por_id[estresse.ANCORA].adverso, trava,
    )
    escolhido = escolhido or estresse.pior_episodio(avaliacao)
    por_ep = {e.id: e for e in episodios}
    if escolhido not in por_ep:
        raise ValueError(f"episódio desconhecido: {escolhido} (opções: {', '.join(por_ep)})")
    ep = por_ep[escolhido]

    # 1ª passada: choque do episódio; cds e primário em R$ dependem de outros
    tipos, choques, caminho, regra = {}, {}, {}, {}
    derivados = {CDS, base.RS_SUP}
    for ind in (i for i in icaap if i.id not in derivados):
        s = series[ind.id]
        tipos[ind.id] = base.tipo_choque(ind, s)
        choques[ind.id] = estresse.choque(
            s, ind.agregacao_anual, ind.frequencia, tipos[ind.id], ep, ind.adverso, trava
        )
        caminho[ind.id] = estresse.aplicar(
            cen.valores.loc[ind.id].to_numpy(float), choques[ind.id], tipos[ind.id], severidade
        )
        regra[ind.id] = "episódio"
    if CDS in por_id:
        tipos[CDS], regra[CDS] = "diff", "Δ EMBI do episódio (p.b.) / 100"
        choques[CDS] = (estresse.choque_cds(choques[EMBI]) if EMBI in choques
                        else np.full(estresse.N_ANOS, np.nan))
        caminho[CDS] = estresse.aplicar(
            cen.valores.loc[CDS].to_numpy(float), choques[CDS], "diff", severidade
        )
    if base.RS_SUP in por_id:
        tipos[base.RS_SUP], regra[base.RS_SUP] = "diff", "identidade: % PIB estressado × PIB nominal estressado"
        pn = base.encadear(cen.pib_nominal.iloc[0], caminho["pib_real_aa"], caminho["ipca"])
        caminho[base.RS_SUP] = caminho[base.PIB_PCT_SUP] / 100 * pn
        choques[base.RS_SUP] = caminho[base.RS_SUP] - cen.valores.loc[base.RS_SUP].to_numpy(float)

    linhas = []
    for ind in icaap:
        b = cen.valores.loc[ind.id].to_numpy(float)
        e, ch = caminho[ind.id], choques[ind.id]
        avisos = []
        if np.isnan(b).any():
            avisos.append(f"SEM BASE: {_anos(np.isnan(b))}")
        if np.isnan(ch).any():
            avisos.append(f"SEM DADO no episódio: {_anos(np.isnan(ch))}")
        fav = favoravel(ind.adverso, b, e)
        if fav.any():
            avisos.append(f"estresse do lado FAVORÁVEL da base: {_anos(fav)}")
        if ind.unidade.startswith("%") and (series[ind.id] >= 0).all() and (e < 0).any():
            avisos.append(f"estresse negativo: {_anos(e < 0)}")

        linha = {"indicador": ind.id, "nome": ind.nome, "unidade": ind.unidade,
                 "agregacao": ind.agregacao_anual, "adverso": ind.adverso}
        for ano, vb, ve in zip(base.ANOS, b, e):
            linha[f"{ano}_base"], linha[f"{ano}_estresse"] = vb, ve
        linha.update(
            choque=tipos[ind.id], origem_base=cen.origem[ind.id], nota_base=cen.nota[ind.id],
            regra_estresse=regra[ind.id], sinalizacao="; ".join(avisos),
        )
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela[COLUNAS_VALOR] = tabela[COLUNAS_VALOR].astype(float).round(3)
    return tabela, ep, avaliacao


def lado_favoravel(tabela: pd.DataFrame) -> pd.DataFrame:
    """Indicadores com algum ano de estresse do lado favorável (a partir dos valores gravados)."""
    achados = []
    for _, r in tabela.iterrows():
        b = np.array([r[f"{a}_base"] for a in base.ANOS], float)
        e = np.array([r[f"{a}_estresse"] for a in base.ANOS], float)
        fav = favoravel(r["adverso"], b, e)
        if fav.any():
            achados.append({"indicador": r["indicador"], "adverso": r["adverso"],
                            "anos": _anos(fav), "dif_max": float(np.nanmax(np.abs((e - b)[fav])))})
    return pd.DataFrame(achados, columns=["indicador", "adverso", "anos", "dif_max"])


PREMISSAS = [
    ("âncora do choque", "choque(t) = valor do episódio em t − valor em t0 (bloco de 12 meses "
     "imediatamente anterior ao início da janela; para séries de fim de período, o valor em t0), "
     "em diferença (taxas, pp, spreads) ou em log (níveis); sem tendência pré-episódio"),
    ("preços de mercado", "ibovespa, sp500, eurusd, vix, ust10 e fed_funds fora das satélites: "
     "base = último valor; estresse = choque do episódio sobre a base"),
    ("cds_5a", "premissa: choque = Δ do EMBI+ Brasil no episódio (p.b.) / 100 somado à base "
     "(o proxy do FRED não cobre os episódios); EMBI+ tem série encerrada em 2024-07"),
    ("primário em R$", "premissa: modela-se só o primário em % PIB (+ = superávit, Focus); "
     "R$ = % PIB × PIB nominal projetado (PIB real × (1+IPCA), Focus), na base e no estresse"),
    ("base", "Focus (mediana da última pesquisa, sem reagregação) para IPCA, PIB, Selic, câmbio, "
     "primário, DBGG e balança comercial; demais: satélites trimestrais"),
    ("satélites", "OLS trimestral, até 2 regressores macro (PIB a/a, Selic, IPCA, câmbio) "
     "+ defasagem, por AICc; projeção trimestral anualizada pelo critério de agregação"),
    ("trajetória macro trimestral", "realizado até o 3º tri do ano corrente; depois, Selic e "
     "câmbio interpolados entre os fins de ano do Focus e PIB a/a e IPCA repartidos em "
     "trimestres iguais, fechando na mediana anual"),
]


def _metadados(cen, vintage, ep, avaliacao, severidade, informado, trava=True) -> pd.DataFrame:
    itens = [
        ("gerado em", date.today().isoformat()),
        ("data do Focus", f"{cen.data_focus:%Y-%m-%d}"),
        ("vintage mais recente dos dados", str(vintage)),
        ("episódio", f"{ep.id}: {ep.nome}"),
        ("janela", f"{ep.inicio:%Y-%m} a {ep.fim:%Y-%m}"),
        ("escolha", "informado por --episodio" if informado else "menor PIB acumulado em 3 anos"),
        ("severidade", severidade),
        ("trava de adversidade", "LIGADA (--trava)" if trava else "desligada (--no-trava)"),
        ("premissa conservadora (trava)",
         "o choque acumulado em cada ano é o mais adverso já atingido até aquele ponto do "
         "episódio (máximo para adverso=alta, mínimo para baixa, partindo de zero em t0): "
         "o estresse nunca reverte para o lado favorável, mesmo que a série se recupere "
         "dentro da janela" if trava else "não aplicada: o choque pode reverter durante a janela"),
        *PREMISSAS,
    ]
    for key, r in avaliacao.iterrows():
        itens.append(
            (f"PIB acumulado sobre a base, {key}",
             f"{r['pib_acum_estresse']:.3f}% (choques somados {r['choque_acum_pp']:.3f} pp)")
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
        xls.sheets["metadados"].column_dimensions["B"].width = 120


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


def gerar(severidade: float = 1.0, episodio: str | None = None, pasta: Path | None = None,
          trava: bool = True) -> Resultado:
    pasta = pasta or pasta_saida()
    catalogo = catalog.load()
    por_id = {i.id: i for i in catalogo}
    series, vintage = dados.carregar(base.ids_necessarios(catalogo))
    cen = base.construir(catalogo, series)
    tabela, ep, avaliacao = montar(
        catalogo, series, cen, estresse.carregar_episodios(), severidade, episodio, trava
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
    meta = _metadados(cen, vintage, ep, avaliacao, severidade, episodio is not None, trava)
    gravar_xlsx(xlsx, tabela, meta, cen.satelites)
    tabela.to_csv(csv, index=False, encoding="utf-8-sig", float_format="%.3f", na_rep="NaN")
    sat = satelites.salvar(cen.satelites, pasta)
    figura(png, tabela, historico, f"Base e estresse ({ep.nome}, severidade {severidade:g}"
           f"{'' if trava else ', sem trava'})")
    return Resultado(tabela, ep, avaliacao, [xlsx, csv, sat, png])
