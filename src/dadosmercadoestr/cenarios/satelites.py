"""Equações satélite trimestrais: OLS com até 2 regressores macro e a defasagem, por AICc.

Regressores macro candidatos (trimestrais): PIB (var. % contra o mesmo trimestre do
ano anterior), Selic (% a.a., fim do trimestre), IPCA (% no trimestre) e câmbio
(variação log % do fim do trimestre). A própria variável defasada um trimestre pode
entrar além dos (no máximo 2) regressores macro. Séries de nível (choque em log)
entram como variação log %; as demais, em nível. A dependente é agregada ao
trimestre pelo mesmo critério da agregação anual (média, fim, soma ou composta).
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

MACRO = ["pib", "selic", "ipca", "cambio"]
LAG = "lag"
MAX_MACRO = 2
MIN_OBS = 20
MAX_TERMOS = MAX_MACRO + 1


def ols(y: np.ndarray, x: np.ndarray) -> dict:
    """`x` sem a constante."""
    X = np.column_stack([np.ones(len(y)), x])
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    ssr = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    s2 = ssr / (n - p)
    se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    k = p + 1  # inclui a variância
    return {
        "beta": beta,
        "se": se,
        "pvalor": 2 * stats.t.sf(np.abs(beta / np.where(se > 0, se, np.nan)), n - p),
        "r2": 1 - ssr / sst if sst else np.nan,
        "erro_padrao": float(np.sqrt(s2)),
        "n": n,
        "aicc": n * np.log(max(ssr, 1e-12) / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1),
    }


def candidatos():
    """1 ou 2 regressores macro, com ou sem a defasagem da dependente."""
    for r in range(1, MAX_MACRO + 1):
        for regs in combinations(MACRO, r):
            yield regs
            yield (*regs, LAG)


def estimar(y: pd.Series, macro: pd.DataFrame) -> dict | None:
    """Melhor equação por AICc, na mesma amostra para todos os candidatos."""
    dados = macro[MACRO].join(y.rename("y")).assign(lag=y.shift(1)).dropna()
    if len(dados) < MIN_OBS:
        return None
    melhor = None
    for regs in candidatos():
        fit = ols(dados["y"].to_numpy(), dados[list(regs)].to_numpy())
        if melhor is None or fit["aicc"] < melhor["aicc"]:
            melhor = {**fit, "regressores": regs}
    melhor["inicio"], melhor["fim"] = str(dados.index[0]), str(dados.index[-1])
    return melhor


def projetar(eq: dict, macro: pd.DataFrame, ultimo: float, ate: pd.Period, desde: pd.Period) -> pd.Series:
    """Recursivo, trimestre a trimestre de `desde` a `ate`.

    `ultimo` é a dependente no trimestre anterior a `desde`.
    """
    saida = {}
    for q in pd.period_range(desde, ate, freq="Q"):
        x = [ultimo if r == LAG else macro.at[q, r] for r in eq["regressores"]]
        ultimo = float(eq["beta"][0] + np.dot(eq["beta"][1:], x))
        saida[q] = ultimo
    return pd.Series(saida, dtype=float)


def linha(indicador: str, dependente: str, eq: dict) -> dict:
    out = {
        "indicador": indicador,
        "dependente": dependente,
        "frequencia": "trimestral",
        "constante": eq["beta"][0],
        "constante_ep": eq["se"][0],
        "constante_p": eq["pvalor"][0],
    }
    for i in range(1, MAX_TERMOS + 1):
        tem = i <= len(eq["regressores"])
        out[f"regressor{i}"] = eq["regressores"][i - 1] if tem else ""
        out[f"coef{i}"] = eq["beta"][i] if tem else np.nan
        out[f"coef{i}_ep"] = eq["se"][i] if tem else np.nan
        out[f"coef{i}_p"] = eq["pvalor"][i] if tem else np.nan
    out.update(
        r2=eq["r2"], erro_padrao=eq["erro_padrao"], n=eq["n"],
        amostra_inicio=eq["inicio"], amostra_fim=eq["fim"],
    )
    return out


def salvar(tabela: pd.DataFrame, pasta: Path) -> Path:
    pasta.mkdir(parents=True, exist_ok=True)
    caminho = pasta / "satelites.csv"
    tabela.to_csv(caminho, index=False, encoding="utf-8", float_format="%.6g")
    return caminho
