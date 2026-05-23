"""Funções de ativação para a rede.

As implementações operam sobre listas de listas para manter a arquitetura
existente simples e compatível com o ambiente sem dependências numéricas.
"""
from typing import List

import math


def relu(x: List[List[float]]) -> List[List[float]]:
    """Aplica ReLU elemento a elemento: max(0, x)."""
    return [[value if value > 0.0 else 0.0 for value in row] for row in x]


def relu_derivative(x: List[List[float]]) -> List[List[float]]:
    """Derivada da ReLU com respeito a `x`: 1 se x > 0, 0 caso contrário."""
    return [[1.0 if value > 0.0 else 0.0 for value in row] for row in x]


def softmax(x: List[List[float]]) -> List[List[float]]:
    """Computa softmax linha a linha de forma numericamente estável."""
    result: List[List[float]] = []
    for row in x:
        if not row:
            result.append([])
            continue

        row_max = max(row)
        if row_max == float("-inf"):
            result.append([1.0 / len(row) for _ in row])
            continue

        exps: List[float] = []
        invalid = False
        for value in row:
            shifted = value - row_max
            try:
                exp_value = math.exp(shifted)
            except OverflowError:
                invalid = True
                break
            if exp_value != exp_value:
                invalid = True
                break
            exps.append(exp_value)

        if invalid:
            result.append([1.0 / len(row) for _ in row])
            continue

        total = sum(exps)
        if total == 0.0 or total != total:
            result.append([1.0 / len(row) for _ in row])
        else:
            result.append([value / total for value in exps])
    return result
