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
  `outlier` (|z| > 5 nas variações) e `sem_dados`.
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
| Ipeadata OData | `confianca_empresarial`, `embi_br` (pendente) |
| FRED | `cds_5a` (proxy), `pib_eua`, `sp500`, `fed_funds`, `ust10`, `vix`, `eurusd` |
| Yahoo Finance | `ibovespa` |
| MDIC Comex Stat | `balanca_comercial` |

## Limitações

- `embi_br`: série inativa no Ipeadata desde julho/2024 (só histórico).
- `cds_5a`: o FRED só publica os últimos 3 anos das séries ICE.
- Focus Top5 de PIB: a fonte só tem dados desde março de 2023.
- `cds_5a`: proxy fraca (OAS de corporativos emergentes), não mede o risco soberano do Brasil.
- `crb`: substituído pelo IC-Br, que é em reais.
- Confiança: ICEI/CNI e ICC Fecomercio-SP no lugar das sondagens FGV (pagas).

## CI

`.github/workflows/update.yml` roda diariamente às 12:30 UTC. Requer o secret `FRED_API_KEY`
(sem ele, usa o fallback em CSV).
