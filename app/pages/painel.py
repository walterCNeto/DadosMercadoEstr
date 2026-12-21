"""Painel: um cartão por série, por bloco (Brasil e Externo)."""

import sys
from datetime import date
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import comum  # noqa: E402

comum.cabecalho("Painel", "Último valor, variação em 1 e 12 meses e sparkline dos últimos 24 meses. "
                          "A bolinha mostra a idade da última data contra o limite de cada frequência.")
raiz = comum.raiz()
hoje = date.today()
itens = [i for i in comum.catalogo(raiz) if not i.id.startswith("focus_")]  # Focus tem página própria
cartoes, sem_dados = {"BRA": [], "EXT": []}, []
contagem = {"verde": 0, "amarelo": 0, "vermelho": 0, "cinza": 0}
for ind in itens:
    s = comum.ler_ultima(raiz, ind.id)
    if s.empty:
        sem_dados.append(ind.id)
        continue
    cor = comum.frescor(ind.frequencia, s.index[-1], ind.status, hoje)[0]
    contagem[cor] += 1
    cartoes[ind.bloco].append(comum.cartao(ind, s, hoje))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Em dia", contagem["verde"])
c2.metric("Atenção", contagem["amarelo"])
c3.metric("Atrasadas", contagem["vermelho"])
c4.metric("Encerradas", contagem["cinza"])

abas = st.tabs([f"{comum.ROTULO_BLOCO[b]} ({b})" for b in ("BRA", "EXT")])
for aba, bloco in zip(abas, ("BRA", "EXT")):
    with aba:
        if cartoes[bloco]:
            st.markdown('<div class="grade">' + "".join(cartoes[bloco]) + "</div>", unsafe_allow_html=True)
        else:
            st.info("Sem séries com dados neste bloco.")
if sem_dados:
    st.caption("Sem dados em data/export: " + ", ".join(sem_dados))
