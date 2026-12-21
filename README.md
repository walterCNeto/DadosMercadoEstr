# DadosMercadoEstr

Coletor de dados macro abertos e gratuitos (Brasil e externo) da tabela ICAAP, para análises
e cenários de 3 anos. Escopo atual: fase 1 (coleta, armazenamento com vintages e qualidade).

## Setup (Windows / PowerShell)

```powershell
conda activate videoenv          # Python 3.11+
pip install -e ".[dev]"
Copy-Item .env.example .env      # opcional: preencha FRED_API_KEY
dme validate-catalog
dme update --all
```

A chave do FRED é gratuita (fred.stlouisfed.org/docs/api/api_key.html). Sem ela o coletor usa o
CSV público do fredgraph e registra um aviso.

## Uso

```powershell
dme update --all                 # ou --id ipca, ou --fonte sgs
dme update --id ipca --start 2010-01-01
dme export --id ipca --format csv             # última versão de cada data
dme export --all --vintages                   # parquet com todas as vintages
dme log --last                   # resultado da última atualização
pytest -m "not live"             # testes sem rede
pytest -m live -s                # baixa 12 meses de cada série
```

## Dados

- `data/dme.duckdb`, tabela `observations(indicator_id, date, value, vintage_ts, source)`.
  Nova linha só quando a data é nova ou o valor mudou.
- A carga inicial vai de 2000 em diante (ou o que a fonte tiver). Depois, cada update re-baixa a
  janela de revisão: diária 30 dias, mensal 90 dias, trimestral 2 anos.
- `data/export/*.parquet` e `data/export/cenarios/` são a única parte versionada de `data/`. Se o banco não tem uma série, o
  `update` a reconstrói do parquet, preservando as vintages (é assim que o CI funciona).
  O commit do CI supõe parquets gerados com `--vintages`.
- O CI é o dono de `data/export`: não commite exports locais. Um banco local já populado não
  importa as vintages novas do CI; para trazê-las, `git pull`, apague `data/dme.duckdb` e rode
  `dme update --all`.
- `data/quality_report.csv`: `stale` (idade acima do normal para a frequência), `gap`,
  `outlier` e `sem_dados`. Outlier: |z| > 5 da variação contra as 60 variações anteriores
  (diff para %, pp e pontos-base e para saldos com zero ou negativos; pct_change para níveis).
- Tabela `run_log(run_ts, indicator_id, status, n_novas, erro, duracao_s)`, `run_ts` em UTC;
  status `ok`, `vazio`, `falha` ou `skip`. O CI publica a rodada como artifact `run_log`.
- Derivadas (`derivada:` no catálogo, `source = derivada`) são recalculadas após o update:
  `ptax_media_mensal`, `icbr_usd`, `primario_rs_sup` e `primario_pib_sup` (positivo = superávit).
- Os valores são gravados como vêm da fonte; `transformacao` no catálogo é só a indicação do
  tratamento na análise.
- No Focus, `date` é a data da pesquisa e o sufixo `_aN` é o ano de referência (ano de `date` + N).

## Fontes e indicadores

Códigos, unidades e notas em [`catalog/indicators.yaml`](catalog/indicators.yaml).

Exibição no app (`app/formatos.py`, única fonte de formatação pt-BR): cada indicador declara `formato` (`moeda_brl|moeda_usd|pct|cambio_brl|cambio_4c|pontos|indice|bp`) e `escala_origem` (`1|1e3|1e6|1e9`, multiplicador até a unidade cheia); `bp_de_pct: true` exibe em p.b. uma série que vem em %. `dme validate-catalog` exige `formato` e `escala_origem`. Só afetam a tela: downloads e `data/export` seguem com o valor bruto.

| Fonte | Indicadores |
|---|---|
| BCB SGS | `desemprego`, `confianca_consumidor`, `primario_rs`, `primario_pib`, `dbgg_pib`, `ptax`, `ipca`, `ipca_livres`, `igpm`, `selic_meta`, `selic_diaria`, `endividamento_pf_renda`, `credito_total`, `credito_total_pib`, `credito_pj_pib`, `credito_pf_pib`, `inad_pf_livres`, `inad_pj_livres`, `inad_total_livres`, `crb` (proxy), `pib_nominal_12m` |
| IBGE SIDRA | `pib_real_aa`, `pib_real_tri`, `pim`, `pmc_ampliado`, `pms` |
| BCB Focus (Olinda) | `focus_{ipca,pib,selic,cambio,primario,dbgg,balanca}_a0..a3` e `focus_top5_{ipca,pib,selic,cambio}_a0..a3` |
| Ipeadata OData | `confianca_empresarial`, `embi_br` (histórico) |
| FRED | `cds_5a` (proxy), `pib_eua`, `fed_funds`, `ust10`, `vix`, `eurusd` |
| Yahoo Finance | `ibovespa`, `sp500` |
| MDIC Comex Stat | `balanca_comercial` |

## Cenários (2027–2029)

```powershell
dme cenarios listar-episodios
dme cenarios gerar                                   # episódio do config.yaml, severidade 1.0
dme cenarios gerar --severidade 1.5 --episodio gfc_2008
dme cenarios gerar --exportar                        # também grava data/export/cenarios (app)
```

O cálculo é `dadosmercadoestr.cenarios.nucleo.gerar(dados, episodio, severidade)`, função pura:
recebe `{id: DataFrame(date, value[, vintage_ts])}` (os parquets de `data/export`), não usa DuckDB,
rede nem matplotlib e devolve o `Resultado`. A CLI só lê o store, chama essa função e grava os
arquivos; o app chama a mesma função.

Saídas em `cenarios/output/` (não versionadas): `cenarios_AAAAMMDD.xlsx` (abas `cenarios`,
`metadados`, `episodios`, `satelites`), `.csv`, `.png` e `satelites.csv`.

- **Anualização** pelo campo `agregacao_anual` do catálogo: `fim`, `media`, `soma` ou `composta`.
- **Base = Focus exato** (mediana da última pesquisa, sem reagregação): IPCA, PIB, Selic, câmbio,
  primário (% PIB, + = superávit), DBGG e saldo da balança comercial (US$ bi × 1e9).
  `ptax_media_mensal` é a média dos câmbios de fim de ano t-1 e t.
- **Preços de mercado** (`ibovespa`, `sp500`, `eurusd`, `vix`, `ust10`, `fed_funds`): sem satélite;
  base = último valor, estresse = choque do episódio sobre a base (são drivers). `pib_eua`: média dos 4 últimos
  trimestres. `sp500` vem do Yahoo (`^GSPC`, desde 1990).
- **Primário:** só `primario_pib_sup` é modelado (Focus); `primario_rs_sup` = % PIB × PIB nominal
  projetado (PIB real × (1+IPCA), âncora no PIB 12 meses do SGS 4382), na base e no estresse.
  As versões "+ = déficit" (`primario_rs`, `primario_pib`) saem da tabela ICAAP.
- **Satélites trimestrais:** OLS com até 2 regressores macro (PIB a/a, Selic fim de tri, IPCA do
  tri, variação log do câmbio) mais a defasagem opcional, por AICc; dependente agregada ao
  trimestre pelo critério anual e anualizada na saída. Níveis entram como variação log.
  A trajetória macro trimestral é o realizado até o 3º tri do ano corrente e, depois, o Focus
  (Selic/câmbio interpolados entre fins de ano; PIB e IPCA em trimestres iguais).
  `satelites.csv` traz n, R², coeficientes, erros-padrão e p-valores.
- **Estresse:** [`cenarios/episodios.yaml`](cenarios/episodios.yaml). Choque do ano k = valor do
  episódio no k-ésimo bloco de 12 meses − valor em t0 (bloco anterior ao início da janela; para
  séries de fim de período, o valor em t0), em log para níveis e em diferença para taxas, pp,
  spreads, fluxos e séries que cruzam zero; sem tendência pré-episódio.
- **Episódio:** [`cenarios/config.yaml`](cenarios/config.yaml) (`episodio_icaap`, hoje
  `recessao_2014`, com justificativa nos metadados); `--episodio` sobrepõe. A aba `episodios`
  traz, para os quatro episódios e a base, PIB acumulado em 3 anos e IPCA, Selic, câmbio,
  inadimplência PF/PJ e desemprego em 2029, como sensibilidade.
- **Encadeamento driver → satélite:** recebem o choque do episódio os drivers `pib_real_aa`,
  `ipca`, `selic_meta`, `ptax`, `embi_br`, `cds_5a`, `ibovespa`, `sp500`, `vix`, `ust10`,
  `fed_funds`, `eurusd`, `pib_eua`, `crb`. Todo indicador com satélite é a mesma equação da base
  projetada com PIB, IPCA, Selic e câmbio estressados; câmbio médio, ICBR e primário em R$ são
  identidades. Sem satélite e sem driver (hoje `primario_pib_sup`, `primario_rs_sup` e
  `balanca_comercial`): `NaN`, com aviso na coluna `sinalizacao`.
- **DBGG:** d(t) = d(t-1)(1+i)/((1+π)(1+g)) − primário(t), com i = Selic média do ano (média dos
  quatro fins de trimestre), π = IPCA, g = PIB real. No estresse é a identidade (primário da
  base, que não tem driver). Na base a tabela mantém o Focus; a identidade e a diferença contra o
  Focus ficam nos `metadados`.
- **Trava de adversidade** (`--trava`, padrão; `--no-trava` desliga): cada indicador ICAAP tem
  `adverso: alta|baixa` e `tipo_choque: nivel|taxa` no catálogo. `nivel`: o choque acumulado em cada
  ano é o mais adverso já atingido (partindo de zero em t0), nunca revertendo. `taxa` (séries que
  já são variação: `pib_real_aa`, `ipca`, `ipca_livres`, `igpm`, `pib_eua`): trava ano a ano, o
  choque favorável vira 0 e o pior valor não é carregado. Documentadas na aba `metadados`.
- **`cds_5a`:** choque = Δ `embi_br` do episódio (p.b.) / 100 somado à base.

## App

App Streamlit de acompanhamento em `app/`, que lê **somente** `data/export/` (parquets e JSON
versionados pelo CI; sem DuckDB e sem rede) e, para as unidades e o status das séries, os YAML
`catalog/` e `cenarios/`. Cache de 1 hora (`st.cache_data(ttl=3600)`).

```powershell
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

| Página | Conteúdo |
|---|---|
| Painel | cartões por bloco (Brasil/Externo): último valor, data, Δ mês e Δ 12m, sparkline de 24 meses e status de atraso por frequência (verde até 75% do limite de `quality.STALE_DAYS`, amarelo até o limite, vermelho acima) |
| Série | até 4 séries, eixo esquerdo/direito por série, período, CSV e, quando há revisão, toggle de vintages |
| Focus | evolução da mediana (ou Top 5) para 2027/2028/2029: IPCA, PIB, Selic e câmbio |
| Cenários | tabela ICAAP base × estresse, figura, seletor de episódio, severidade 0,5–2,0 e trava; abas de sensibilidade (4 episódios) e premissas/metadados; recalcula com `nucleo.gerar` |
| Qualidade | `run_log` da última rodada, séries com falha ou atraso e outliers |

Arquivos que o CI grava em `data/export/` para o app (só reescritos se o conteúdo mudou):
`cenarios/cenarios_latest.parquet`, `cenarios/metadados_latest.json`,
`cenarios/episodios_latest.parquet`, `run_log_latest.parquet` e `quality_latest.parquet`
(`dme cenarios gerar --exportar` e `dme export-status`). O `gerado_em` do JSON não conta como
mudança. O `run_log` e o relatório de qualidade mudam a cada rodada, então o CI commita ambos
todo dia.

### Deploy no Streamlit Cloud

1. Rode o workflow `update` uma vez (Actions → update → Run workflow), para o CI gravar em
   `data/export` as séries novas do catálogo e os arquivos acima. Sem isso a página Cenários avisa
   quais séries faltam e as de Qualidade mostram que o export ainda não existe.
2. Em share.streamlit.io, **Create app** → repositório do projeto, branch `main`, **Main file path**
   `app/streamlit_app.py`; em *Advanced settings*, Python 3.11.
3. O Cloud instala o `requirements.txt` da raiz (não o `pyproject.toml`): o app não instala o
   pacote, ele põe `src/` no `sys.path`. O tema está em `.streamlit/config.toml`.
4. A cada commit do CI o Cloud reinicia o app; sem reinício, o cache expira em 1 hora.

Testes do app: `pytest tests/test_app.py` (`streamlit.testing.AppTest` com dados sintéticos de
`tests/sintetico.py`).

## Limitações

- `embi_br`: série congelada, inativa no Ipeadata desde julho/2024 (`status: historico`).
- `cds_5a`: o FRED só publica os últimos 3 anos das séries ICE.
- Focus Top5 de PIB: a fonte só tem dados desde março de 2023.
- `cds_5a`: proxy fraca (OAS de corporativos da América Latina), não mede o risco soberano do Brasil.
- `crb`: substituído pelo IC-Br, que é em reais.
- Confiança: ICEI/CNI e ICC Fecomercio-SP no lugar das sondagens FGV (pagas).

## CI

`.github/workflows/update.yml` roda diariamente às 12:30 UTC. Requer o secret `FRED_API_KEY`
(sem ele, usa o fallback em CSV). Depois do `dme update --all` ele roda `dme cenarios gerar
--exportar` (falha não bloqueia o commit dos dados, mas marca o job como falho) e
`dme export-status`, e commita `data/export` (parquets de séries e arquivos do app).
