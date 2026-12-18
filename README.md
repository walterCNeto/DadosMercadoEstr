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
- `data/export/*.parquet` é a única parte versionada de `data/`. Se o banco não tem uma série, o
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

| Fonte | Indicadores |
|---|---|
| BCB SGS | `desemprego`, `confianca_consumidor`, `primario_rs`, `primario_pib`, `dbgg_pib`, `ptax`, `ipca`, `ipca_livres`, `igpm`, `selic_meta`, `selic_diaria`, `endividamento_pf_renda`, `credito_total`, `credito_total_pib`, `credito_pj_pib`, `credito_pf_pib`, `inad_pf_livres`, `inad_pj_livres`, `inad_total_livres`, `crb` (proxy) |
| IBGE SIDRA | `pib_real_aa`, `pib_real_tri`, `pim`, `pmc_ampliado`, `pms` |
| BCB Focus (Olinda) | `focus_{ipca,pib,selic,cambio}_a0..a3` e `focus_top5_{ipca,pib,selic,cambio}_a0..a3` |
| Ipeadata OData | `confianca_empresarial`, `embi_br` (histórico) |
| FRED | `cds_5a` (proxy), `pib_eua`, `sp500`, `fed_funds`, `ust10`, `vix`, `eurusd` |
| Yahoo Finance | `ibovespa` |
| MDIC Comex Stat | `balanca_comercial` |

## Cenários (2027–2029)

```powershell
dme cenarios listar-episodios
dme cenarios gerar                                   # pior episódio, severidade 1.0
dme cenarios gerar --severidade 1.5 --episodio gfc_2008
```

Saídas em `cenarios/output/` (não versionadas): `cenarios_AAAAMMDD.xlsx` (abas `cenarios`,
`metadados`, `satelites`), `.csv`, `.png` e `satelites.csv`.

- **Anualização** pelo campo `agregacao_anual` do catálogo: `fim`, `media`, `soma` ou `composta`.
- **Base:** IPCA, PIB, Selic e câmbio pela mediana Focus mais recente; `ptax_media_mensal` é a
  média dos câmbios de fim de ano t-1 e t. `sp500`, `vix`, `ust10`, `fed_funds`, `eurusd`,
  `cds_5a` e `embi_br` repetem o último valor; `pib_eua`, a média dos últimos 4 trimestres.
  Derivadas seguem a identidade do catálogo.
- **Satélites:** OLS anual até o último ano encerrado, com 1 ou 2 regressores entre PIB, Selic,
  IPCA, variação do câmbio e a própria defasagem (a defasagem conta no limite), escolhidos por
  AICc. Níveis entram como variação log. O ano corrente é o ano móvel até o último dado.
- **Estresse:** [`cenarios/episodios.yaml`](cenarios/episodios.yaml). Choque = bloco de 12 meses
  do episódio menos a média dos 3 blocos anteriores (em log para níveis, em diferença para taxas,
  pp, spreads, fluxos e séries que cruzam zero). Vale o episódio inteiro com menor PIB acumulado.
  Sem dado: `NaN`, com aviso na coluna `sinalizacao`.

## Limitações

- `embi_br`: série congelada, inativa no Ipeadata desde julho/2024 (`status: historico`).
- `cds_5a`: o FRED só publica os últimos 3 anos das séries ICE.
- Focus Top5 de PIB: a fonte só tem dados desde março de 2023.
- `cds_5a`: proxy fraca (OAS de corporativos da América Latina), não mede o risco soberano do Brasil.
- `crb`: substituído pelo IC-Br, que é em reais.
- Confiança: ICEI/CNI e ICC Fecomercio-SP no lugar das sondagens FGV (pagas).

## CI

`.github/workflows/update.yml` roda diariamente às 12:30 UTC. Requer o secret `FRED_API_KEY`
(sem ele, usa o fallback em CSV).
