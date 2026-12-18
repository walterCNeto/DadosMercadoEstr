"""Séries derivadas: expressões aritméticas sobre ids do catálogo."""

import ast
import operator
from datetime import date

import pandas as pd

_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _monthly_mean(s: pd.Series, today: date) -> pd.Series:
    """Média por mês, datada no dia 1; o mês em andamento fica de fora."""
    s = s[s.index < pd.Timestamp(today).replace(day=1)]
    return s.resample("MS").mean().dropna()


_FUNCTIONS = {"media_mensal": _monthly_mean}


def _walk(node, series: dict, today: date):
    if isinstance(node, ast.Name):
        return series[node.id]
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -_walk(node.operand, series, today)
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _walk(node.left, series, today)
        right = _walk(node.right, series, today)
        return _BINARY[type(node.op)](left, right)
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCTIONS
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Name)
        and not node.keywords
    ):
        return _FUNCTIONS[node.func.id](series[node.args[0].id], today)
    raise ValueError(f"expressão não suportada: {ast.unparse(node)}")


def refs(expr: str) -> set[str]:
    """Ids citados na expressão; levanta ValueError se ela for inválida."""
    try:
        tree = ast.parse(expr, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"expressão inválida: {expr!r}") from exc
    funcs = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    names = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in funcs
    }
    if not names:
        raise ValueError(f"expressão sem séries: {expr!r}")
    dummy = pd.Series([1.0], index=pd.DatetimeIndex(["2000-01-01"]))
    _walk(tree, dict.fromkeys(names, dummy), date(2001, 1, 1))  # checa a sintaxe
    return names


def evaluate(expr: str, frames: dict, today: date | None = None) -> pd.DataFrame:
    """Avalia sobre DataFrames [date, value]; só datas presentes em todas."""
    series = {
        k: pd.Series(df["value"].to_numpy(), index=pd.DatetimeIndex(df["date"]))
        for k, df in frames.items()
    }
    out = _walk(ast.parse(expr, mode="eval").body, series, today or date.today())
    out = out.replace([float("inf"), float("-inf")], float("nan")).dropna()
    return pd.DataFrame({"date": out.index, "value": out.to_numpy()})


def plan(selected, catalog) -> list:
    """Derivadas a recalcular (as selecionadas e as que dependem do que foi
    selecionado), ordenadas para que dependências venham antes."""
    by_id = {i.id: i for i in catalog}
    deps = {i.id: refs(i.derivada) for i in catalog if i.derivada}
    touched = {i.id for i in selected}
    ordered: list[str] = []
    seen: set[str] = set()

    def visit(key):
        if key in seen or key not in deps:
            return
        seen.add(key)
        for dep in sorted(deps[key]):
            visit(dep)
        ordered.append(key)

    for key in deps:
        visit(key)
    targets = []
    for key in ordered:
        if key in touched or deps[key] & touched:
            touched.add(key)
            targets.append(by_id[key])
    return targets
