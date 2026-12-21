"""Monta a tabela ICAAP e grava xlsx, csv, satélites e figura."""

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from .. import catalog, config
from .. import derived
from . import base, dados, estresse, satelites

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLUNAS_VALOR = [f"{a}_{c}" for a in base.ANOS for c in ("base", "estresse")]
COLUNAS_TELA = ["indicador", *COLUNAS_VALOR]
TOL = 1e-9
CDS, EMBI, DBGG = "cds_5a", "embi_br", "dbgg_pib"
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
    sensibilidade: pd.DataFrame
    arquivos: list
    equacoes: pd.DataFrame
    justificativa: str = ""


@dataclass
class Estresse:
    caminho: dict  # id -> valores nos anos do horizonte
    choques: dict
    regra: dict
    tipos: dict  # diff | log (forma do choque)


def pasta_saida() -> Path:
    return config.root() / "cenarios" / "output"


def _anos(mascara) -> str:
    return ", ".join(str(a) for a, m in zip(base.ANOS, mascara) if m)


def favoravel(adverso: str, base_, estresse_) -> np.ndarray:
    """Anos em que o estresse fica do lado favorável da base."""
    b, e = np.asarray(base_, float), np.asarray(estresse_, float)
    with np.errstate(invalid="ignore"):
        return (e < b - TOL) if adverso == "alta" else (e > b + TOL)


def estressar(catalogo, series, cen: base.Base, ep: estresse.Episodio, severidade=1.0,
              trava=True) -> Estresse:
    """Estresse de um episódio: drivers recebem o choque; o resto é projetado ou identidade.

    1. drivers (`estresse.DRIVERS`): base + choque do episódio (trava por `tipo_choque`);
    2. satélites: a mesma equação da base, sobre o macro trimestral com os drivers
       PIB, IPCA, Selic e câmbio estressados;
    3. identidades (câmbio médio, ICBR, primário em R$, DBGG); 4. o resto fica NaN.
    """
    icaap = [i for i in catalogo if i.icaap]
    faltam = [i.id for i in icaap if i.adverso not in ("alta", "baixa")]
    if faltam:
        raise ValueError(f"indicadores sem `adverso` no catálogo: {faltam}")
    faltam = [i.id for i in icaap if i.tipo_choque not in estresse.TIPOS_CHOQUE]
    if faltam:
        raise ValueError(f"indicadores sem `tipo_choque` no catálogo: {faltam}")
    por_id = {i.id: i for i in icaap}
    nan3 = np.full(estresse.N_ANOS, np.nan)
    tipos, choques, caminho, regra = {}, {}, {}, {}

    def valores_base(key):
        return cen.valores.loc[key].to_numpy(float)

    def registra(key, valores, forma, texto):
        caminho[key], tipos[key], regra[key] = np.asarray(valores, float), forma, texto
        choques[key] = caminho[key] - valores_base(key)

    for ind in (i for i in icaap if i.id in estresse.DRIVERS and i.id != CDS):
        forma = base.forma_choque(ind, series[ind.id])
        tipos[ind.id] = forma
        choques[ind.id] = estresse.choque(
            series[ind.id], ind.agregacao_anual, ind.frequencia, forma, ep, ind.adverso,
            trava, ind.tipo_choque,
        )
        caminho[ind.id] = estresse.aplicar(valores_base(ind.id), choques[ind.id], forma, severidade)
        regra[ind.id] = f"driver: choque do episódio ({ind.tipo_choque})"
    if CDS in por_id:
        tipos[CDS], regra[CDS] = "diff", "driver: Δ EMBI do episódio (p.b.) / 100"
        choques[CDS] = estresse.choque_cds(choques[EMBI]) if EMBI in choques else nan3.copy()
        caminho[CDS] = estresse.aplicar(valores_base(CDS), choques[CDS], "diff", severidade)

    # satélites: mesma equação da base, macro trimestral com os drivers estressados
    macro_q = None
    if cen.eqs:
        faltam = [k for k in base.ANCORAS if k not in caminho]
        if faltam:
            raise ValueError(f"satélites exigem os drivers {faltam} no catálogo icaap")
        macro_q = base.macro_estresse(cen, caminho)
        proj = base.reprojetar_satelites(cen, macro_q, ignorar=set(caminho))
        for key, valores in proj.items():
            registra(key, valores, cen.eqs[key]["tipo"], "satélite com drivers estressados")

    # identidades
    if "ptax_media_mensal" in por_id and "ptax" in caminho and "ptax" in cen.corrente:
        fx = np.array([cen.corrente["ptax"], *caminho["ptax"]])
        registra("ptax_media_mensal", (fx[1:] + fx[:-1]) / 2, "diff",
                 "identidade: média dos câmbios de fim de ano t-1 e t estressados")
    pendentes = [i for i in icaap if i.derivada and i.id not in caminho
                 and i.id not in (base.RS_SUP, base.PIB_PCT_SUP)]
    while True:
        prontos = [i for i in pendentes if i.id not in caminho
                   and derived.refs(i.derivada) <= set(caminho)]
        if not prontos:
            break
        for ind in prontos:
            frames = {
                d: pd.DataFrame({"date": pd.to_datetime([f"{a}-01-01" for a in base.ANOS]),
                                 "value": caminho[d]})
                for d in derived.refs(ind.derivada)
            }
            registra(ind.id, derived.evaluate(ind.derivada, frames)["value"].to_numpy(), "diff",
                     f"identidade: {ind.derivada}")
    if base.RS_SUP in por_id and cen.pib_nominal is not None and {"pib_real_aa", "ipca"} <= set(caminho):
        pn = base.encadear(cen.pib_nominal.iloc[0], caminho["pib_real_aa"], caminho["ipca"])
        pct = caminho.get(base.PIB_PCT_SUP, nan3)
        registra(base.RS_SUP, pct / 100 * pn, "diff",
                 "identidade: % PIB estressado × PIB nominal estressado")
    if DBGG in por_id and macro_q is not None and {"pib_real_aa", "ipca"} <= set(caminho):
        if base.PIB_PCT_SUP in caminho and not np.isnan(caminho[base.PIB_PCT_SUP]).any():
            primario, origem = caminho[base.PIB_PCT_SUP], "primário estressado"
        elif base.PIB_PCT_SUP in cen.valores.index:
            primario, origem = valores_base(base.PIB_PCT_SUP), "primário da base (sem satélite)"
        else:
            primario, origem = nan3, "sem primário"
        registra(
            DBGG,
            base.dinamica_divida(cen.corrente[DBGG], base.selic_media(macro_q),
                                 caminho["ipca"], caminho["pib_real_aa"], primario),
            "diff", f"identidade da dívida: d(t-1)(1+Selic média)/((1+IPCA)(1+PIB)) − primário; {origem}",
        )

    for ind in icaap:  # sem driver, satélite nem identidade
        if ind.id not in caminho:
            tipos[ind.id], regra[ind.id] = "diff", "sem satélite nem driver: não estressado"
            caminho[ind.id], choques[ind.id] = nan3.copy(), nan3.copy()
    return Estresse(caminho, choques, regra, tipos)


def tabela_icaap(catalogo, series, cen: base.Base, est: Estresse) -> pd.DataFrame:
    linhas = []
    for ind in (i for i in catalogo if i.icaap):
        b = cen.valores.loc[ind.id].to_numpy(float)
        e = est.caminho[ind.id]
        avisos = []
        if np.isnan(b).any():
            avisos.append(f"SEM BASE: {_anos(np.isnan(b))}")
        if np.isnan(e).any():
            r = est.regra[ind.id]
            motivo = ("SEM ESTRESSE (sem satélite nem driver)" if r.startswith("sem ")
                      else "SEM DADO no episódio" if r.startswith("driver")
                      else "SEM ESTRESSE (insumo sem estresse)")
            avisos.append(f"{motivo}: {_anos(np.isnan(e))}")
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
            choque=est.tipos[ind.id], tipo_choque=ind.tipo_choque, origem_base=cen.origem[ind.id],
            nota_base=cen.nota[ind.id], regra_estresse=est.regra[ind.id],
            sinalizacao="; ".join(avisos),
        )
        linhas.append(linha)
    tabela = pd.DataFrame(linhas)
    tabela[COLUNAS_VALOR] = tabela[COLUNAS_VALOR].astype(float).round(3)
    return tabela


def montar(catalogo, series, cen: base.Base, ep: estresse.Episodio, severidade=1.0, trava=True):
    """(tabela, estresse) de um episódio."""
    est = estressar(catalogo, series, cen, ep, severidade, trava)
    return tabela_icaap(catalogo, series, cen, est), est


SENSIBILIDADE = [  # coluna, indicador, ano
    ("ipca_2029", "ipca"), ("selic_2029", "selic_meta"), ("cambio_2029", "ptax"),
    ("inad_pf_2029", "inad_pf_livres"), ("inad_pj_2029", "inad_pj_livres"),
    ("desemprego_2029", "desemprego"),
]


def sensibilidade(cen: base.Base, estresses: dict, episodios, escolhido: str) -> pd.DataFrame:
    """Aba `episodios`: PIB acumulado e variáveis-chave em 2029, base e cada episódio."""
    ult = base.ANOS[-1]

    def linha(rotulo, nome, janela, marca, valores):
        l = {"episodio": rotulo, "nome": nome, "janela": janela, "escolhido": marca}
        pib = valores.get("pib_real_aa")
        l["pib_acum_3a"] = estresse.pib_acumulado(pib) if pib is not None else np.nan
        for col, key in SENSIBILIDADE:
            v = valores.get(key)
            l[col] = float(v[base.ANOS.index(ult)]) if v is not None else np.nan
        return l

    linhas = [linha("base", "Cenário base (Focus + satélites)", "", "",
                    {k: cen.valores.loc[k].to_numpy(float) for k in cen.valores.index})]
    for ep in episodios:
        linhas.append(linha(ep.id, ep.nome, f"{ep.inicio:%Y-%m} a {ep.fim:%Y-%m}",
                            "sim" if ep.id == escolhido else "", estresses[ep.id].caminho))
    return pd.DataFrame(linhas)


def resumo_satelites(eqs: pd.DataFrame) -> pd.DataFrame:
    """indicador, regressores, n, R² e sinais dos coeficientes (de satelites.csv)."""
    linhas = []
    for _, r in eqs.iterrows():
        regs = [r[f"regressor{i}"] for i in range(1, satelites.MAX_TERMOS + 1)
                if isinstance(r[f"regressor{i}"], str) and r[f"regressor{i}"]]
        sinais = [("+" if r[f"coef{i}"] > 0 else "-") for i in range(1, len(regs) + 1)]
        linhas.append({"indicador": r["indicador"], "regressores": " ".join(regs),
                       "n": int(r["n"]), "r2": r["r2"], "sinais": " ".join(sinais)})
    return pd.DataFrame(linhas, columns=["indicador", "regressores", "n", "r2", "sinais"])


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
     "em diferença (taxas, pp, spreads) ou em log (níveis); sem tendência pré-episódio. Para "
     "séries em taxa a âncora é a taxa dos 12 meses anteriores à janela (IPCA, IGP-M: acumulada)"),
    ("drivers", "recebem o choque do episódio: " + ", ".join(estresse.DRIVERS) + ". Todo indicador "
     "com satélite é projetado pela mesma equação da base sobre o macro trimestral estressado "
     "(PIB, IPCA, Selic, câmbio). Sem satélite e sem driver: NaN sinalizado"),
    ("cds_5a", "premissa: choque = Δ do EMBI+ Brasil no episódio (p.b.) / 100 somado à base "
     "(o proxy do FRED não cobre os episódios); EMBI+ tem série encerrada em 2024-07"),
    ("primário em R$", "premissa: modela-se só o primário em % PIB (+ = superávit, Focus); "
     "R$ = % PIB × PIB nominal (PIB real × (1+IPCA)); no estresse depende do primário em % PIB, "
     "que não tem driver nem satélite (NaN)"),
    ("DBGG", "identidade d(t) = d(t-1)(1+i)/((1+π)(1+g)) − primário(t), i = Selic média do ano "
     "(média dos 4 fins de trimestre), π = IPCA, g = PIB real, primário em % PIB (+ = superávit); "
     "ponto de partida = DBGG do Focus no ano corrente. Na base a tabela mantém o Focus; "
     "a identidade aparece só como checagem. No estresse sem primário estressado, usa-se o da base"),
    ("base", "Focus (mediana da última pesquisa, sem reagregação) para IPCA, PIB, Selic, câmbio, "
     "primário, DBGG e balança comercial; demais: satélites trimestrais"),
    ("satélites", "OLS trimestral, até 2 regressores macro (PIB a/a, Selic, IPCA, câmbio) "
     "+ defasagem, por AICc; projeção trimestral anualizada pelo critério de agregação"),
    ("trajetória macro trimestral", "realizado até o 3º tri do ano corrente; depois, Selic e "
     "câmbio interpolados entre os fins de ano (Focus na base, estressados no estresse) e PIB a/a "
     "e IPCA repartidos em trimestres iguais, fechando no valor anual"),
]


def checagem_dbgg(cen: base.Base) -> list:
    """Identidade da dívida sobre a base contra o DBGG do Focus, por ano."""
    ident = base.divida_base(cen)
    if ident is None:
        return [("DBGG: identidade na base vs Focus", "indisponível")]
    focus = cen.valores.loc[DBGG].to_numpy(float)
    return [(f"DBGG {a}: identidade na base vs Focus (% PIB)",
             f"identidade {i:.3f} | Focus {f:.3f} | diferença {i - f:+.3f} p.p.")
            for a, i, f in zip(base.ANOS, ident, focus)]


def _metadados(cen, vintage, ep, severidade, origem_escolha, justificativa, trava=True) -> pd.DataFrame:
    itens = [
        ("gerado em", date.today().isoformat()),
        ("data do Focus", f"{cen.data_focus:%Y-%m-%d}"),
        ("vintage mais recente dos dados", str(vintage)),
        ("episódio", f"{ep.id}: {ep.nome}"),
        ("janela", f"{ep.inicio:%Y-%m} a {ep.fim:%Y-%m}"),
        ("escolha", origem_escolha),
        ("justificativa do episódio", justificativa),
        ("outros episódios", "aba `episodios`: sensibilidade (PIB acumulado e variáveis-chave em 2029)"),
        ("severidade", severidade),
        ("trava de adversidade", "LIGADA (--trava)" if trava else "desligada (--no-trava)"),
        ("premissa conservadora (trava, tipo_choque=nivel)",
         "o choque acumulado em cada ano é o mais adverso já atingido até aquele ponto do "
         "episódio (máximo para adverso=alta, mínimo para baixa, partindo de zero em t0): "
         "o estresse nunca reverte para o lado favorável, mesmo que a série se recupere "
         "dentro da janela" if trava else "não aplicada: o choque pode reverter durante a janela"),
        ("trava ano a ano (tipo_choque=taxa)",
         "séries que já são variação (PIB, IPCA, IPCA livres, IGP-M, PIB EUA): em cada ano, "
         "choque no sentido favorável vira 0 e o adverso é mantido, sem carregar o pior valor "
         "para os anos seguintes" if trava else "não aplicada"),
        *PREMISSAS,
        *checagem_dbgg(cen),
    ]
    return pd.DataFrame(itens, columns=["campo", "valor"])


def gravar_xlsx(caminho: Path, tabela, metadados, equacoes, sensib=None) -> None:
    with pd.ExcelWriter(caminho, engine="openpyxl") as xls:
        tabela.to_excel(xls, sheet_name="cenarios", index=False, na_rep="NaN")
        metadados.to_excel(xls, sheet_name="metadados", index=False)
        if sensib is not None:
            sensib.round(3).to_excel(xls, sheet_name="episodios", index=False, na_rep="NaN")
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

    cfg = estresse.carregar_config()
    episodios = estresse.carregar_episodios()
    escolhido = episodio or cfg["episodio_icaap"]
    por_ep = {e.id: e for e in episodios}
    if escolhido not in por_ep:
        raise ValueError(f"episódio desconhecido: {escolhido} (opções: {', '.join(por_ep)})")
    ep = por_ep[escolhido]
    origem = ("informado por --episodio (sobrepõe cenarios/config.yaml)" if episodio
              else "cenarios/config.yaml: episodio_icaap")
    justificativa = str(cfg.get("justificativa", "")).strip() if not episodio else \
        "episódio informado na linha de comando; ver justificativa do config.yaml para o padrão"

    estresses = {e.id: estressar(catalogo, series, cen, e, severidade, trava) for e in episodios}
    tabela = tabela_icaap(catalogo, series, cen, estresses[ep.id])
    sensib = sensibilidade(cen, estresses, episodios, ep.id)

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
    meta = _metadados(cen, vintage, ep, severidade, origem, justificativa, trava)
    gravar_xlsx(xlsx, tabela, meta, cen.satelites, sensib)
    tabela.to_csv(csv, index=False, encoding="utf-8-sig", float_format="%.3f", na_rep="NaN")
    sat = satelites.salvar(cen.satelites, pasta)
    figura(png, tabela, historico, f"Base e estresse ({ep.nome}, severidade {severidade:g}"
           f"{'' if trava else ', sem trava'})")
    return Resultado(tabela, ep, sensib, [xlsx, csv, sat, png], cen.satelites, justificativa)
