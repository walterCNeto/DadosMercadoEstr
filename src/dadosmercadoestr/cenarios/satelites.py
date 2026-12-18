"""Equações satélite anuais: OLS com 1 ou 2 regressores, escolhidos por AICc.

Candidatos: PIB (%), Selic (% a.a., fim), IPCA (%), câmbio (variação log %, fim
de ano) e a própria variável defasada. Séries de nível (choque em log) entram
como variação log %; as demais, em nível.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

MACRO = ["pib", "selic", "ipca", "cambio"]
LAG = "lag"
MIN_OBS = 8


def ols(y: np.ndarray, x: np.ndarray) -> dict:
    """`x` sem a constante."""
    X = np.column_stack([np.ones(len(y)), x])
    n, p = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    resid = y - X @ beta
    ssr = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    s2 = ssr / (n - p)
    k = p + 1  # inclui a variância
    return {
        "beta": beta,
        "se": np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X))),
        "r2": 1 - ssr / sst if sst else np.nan,
        "erro_padrao": float(np.sqrt(s2)),
        "n": n,
        "aicc": n * np.log(max(ssr, 1e-12) / n) + 2 * k + 2 * k * (k + 1) / (n - k - 1),
    }


def estimar(y: pd.Series, macro: pd.DataFrame, max_reg: int = 2) -> dict | None:
    """Melhor equação por AICc, na mesma amostra para todos os candidatos."""
    dados = macro[MACRO].assign(y=y, lag=y.shift(1)).dropna()
    if len(dados) < MIN_OBS:
        return None
    melhor = None
    for r in range(1, max_reg + 1):
        for regs in combinations(MACRO + [LAG], r):
            fit = ols(dados["y"].to_numpy(), dados[list(regs)].to_numpy())
            if melhor is None or fit["aicc"] < melhor["aicc"]:
                melhor = {**fit, "regressores": regs}
    melhor["inicio"], melhor["fim"] = int(dados.index[0]), int(dados.index[-1])
    return melhor


def projetar(eq: dict, macro: pd.DataFrame, ultimo: float, anos) -> pd.Series:
    """Recursivo: `ultimo` é o valor da dependente no ano anterior a `anos[0]`."""
    saida = {}
    for ano in anos:
        x = [ultimo if r == LAG else macro.at[ano, r] for r in eq["regressores"]]
        ultimo = float(eq["beta"][0] + np.dot(eq["beta"][1:], x))
        saida[ano] = ultimo
    return pd.Series(saida, dtype=float)


def linha(indicador: str, dependente: str, eq: dict) -> dict:
    out = {
        "indicador": indicador,
        "dependente": dependente,
        "constante": eq["beta"][0],
        "constante_ep": eq["se"][0],
    }
    for i in (1, 2):
        tem = i <= len(eq["regressores"])
        out[f"regressor{i}"] = eq["regressores"][i - 1] if tem else ""
        out[f"coef{i}"] = eq["beta"][i] if tem else np.nan
        out[f"coef{i}_ep"] = eq["se"][i] if tem else np.nan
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
