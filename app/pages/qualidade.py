"""Qualidade: run_log da última rodada, séries com falha ou atraso e outliers."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402

comum.cabecalho("Qualidade", "Resultado da última atualização e relatório de qualidade (staleness, "
                             "lacunas e outliers), exportados pelo CI.")
raiz = comum.raiz()
cat = comum.por_id(raiz)
nome = lambda k: f"{cat[k].nome} ({k})" if k in cat else k  # noqa: E731


def formata(df: pd.DataFrame) -> pd.DataFrame:
    """Datas e valores no formato de cada série (a coluna `indicator_id` ainda é o id)."""
    df = df.copy()
    ids = df["indicator_id"].tolist()
    df["date"] = [comum.fmt_data(d, cat[k]) if k in cat and pd.notna(d) else ("—" if pd.isna(d) else str(d))
                  for d, k in zip(df["date"], ids)]
    df["value"] = [comum.fmt_ind(cat[k], v) if k in cat else comum.num(v) for k, v in zip(ids, df["value"])]
    return df

run_log = comum.ler_arquivo(raiz, "run_log_latest.parquet")
quali = comum.ler_arquivo(raiz, "quality_latest.parquet")

st.subheader("Última rodada")
if run_log is None or run_log.empty:
    st.info("run_log_latest.parquet ainda não existe: o CI o cria na próxima atualização.")
else:
    contagem = run_log["status"].value_counts()
    c = st.columns(6)
    c[0].metric("Séries", len(run_log))
    for col, st_ in zip(c[1:5], ("ok", "vazio", "falha", "skip")):
        col.metric({"ok": "Ok", "vazio": "Vazio", "falha": "Falha", "skip": "Puladas"}[st_],
                   int(contagem.get(st_, 0)))
    c[5].metric("Linhas novas", int(run_log["n_novas"].sum()))
    st.caption(f"Início da rodada (UTC): {pd.Timestamp(run_log['run_ts'].max()):%d/%m/%y %H:%M} · "
               f"duração somada das séries: {comum.num(run_log['duracao_s'].sum(), 1)} s")
    problemas = run_log[run_log["status"] != "ok"].copy()
    if problemas.empty:
        st.success("Todas as séries foram atualizadas sem falha.")
    else:
        problemas["indicator_id"] = problemas["indicator_id"].map(nome)
        st.dataframe(problemas[["indicator_id", "status", "erro", "duracao_s"]].rename(columns={
            "indicator_id": "Série", "status": "Status", "erro": "Erro", "duracao_s": "Duração (s)"}),
            hide_index=True, use_container_width=True)
    with st.expander("run_log completo"):
        st.dataframe(run_log, hide_index=True, use_container_width=True)

st.subheader("Séries com atraso ou sem dados")
if quali is None:
    st.info("quality_latest.parquet ainda não existe: o CI o cria na próxima atualização.")
else:
    atraso = quali[quali["check"].isin(["stale", "sem_dados"])].copy()
    if atraso.empty:
        st.success("Nenhuma série atrasada.")
    else:
        atraso = formata(atraso)
        atraso["indicator_id"] = atraso["indicator_id"].map(nome)
        st.dataframe(atraso[["indicator_id", "check", "date", "value", "detail"]].rename(columns={
            "indicator_id": "Série", "check": "Checagem", "date": "Última data", "value": "Último valor",
            "detail": "Detalhe"}), hide_index=True, use_container_width=True)

    st.subheader("Outliers")
    out = quali[quali["check"] == "outlier"].copy()
    if out.empty:
        st.success("Nenhum outlier (|z| > 5).")
    else:
        escolha = st.selectbox("Série", ["Todas", *sorted(out["indicator_id"].unique())],
                               format_func=lambda k: k if k == "Todas" else nome(k))
        if escolha != "Todas":
            out = out[out["indicator_id"] == escolha]
        out = out.sort_values("date", ascending=False)
        st.caption(f"{len(out)} ocorrências (variação com |z| > 5 contra as 60 anteriores)")
        out = formata(out)
        out["indicator_id"] = out["indicator_id"].map(nome)
        st.dataframe(out.head(300)[["indicator_id", "date", "value", "detail"]].rename(columns={
            "indicator_id": "Série", "date": "Data", "value": "Valor", "detail": "z"}),
            hide_index=True, use_container_width=True)

    lacunas = quali[quali["check"] == "gap"]
    with st.expander(f"Lacunas ({len(lacunas)})"):
        lac = formata(lacunas)
        lac["indicator_id"] = lac["indicator_id"].map(nome)
        st.dataframe(lac[["indicator_id", "date", "value", "detail"]].rename(columns={
            "indicator_id": "Série", "date": "Data", "value": "Valor", "detail": "Detalhe"}),
            hide_index=True, use_container_width=True)
