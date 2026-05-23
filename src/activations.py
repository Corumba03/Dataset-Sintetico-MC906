"""Funções de ativação para a rede.

Implementações operam sobre matrizes (lista de linhas).
"""
from typing import List
import math

def relu(x: List[List[float]]) -> List[List[float]]:
    """Aplica ReLU elemento a elemento: max(0, x)."""
    return [[v if v > 0.0 else 0.0 for v in row] for row in x]

def relu_derivative(x: List[List[float]]) -> List[List[float]]:
    """Derivada da ReLU com respeito a `x`: 1 se x>0, 0 caso contrário (inclui x==0 como 0).

    Retorna matriz de mesmas dimensões contendo 0/1.
    """
    return [[1.0 if v > 0.0 else 0.0 for v in row] for row in x]


def softmax(x: List[List[float]]) -> List[List[float]]:
    """Computa softmax linha a linha de forma numericamente estável.

    Para cada linha: y = exp(x - max(x)) / sum(exp(x - max(x))).
    """
    result: List[List[float]] = []
    for row in x:
        if not row:
            result.append([])
            continue
        m = max(row)
        if m == float('-inf'):
            # todos -inf -> distribuir uniformemente
            n = len(row)
            result.append([1.0 / n for _ in row])
            continue
        exps = [math.exp(v - m) for v in row]
        # proteger contra NaNs/overflow
        if any(math.isnan(e) for e in exps):
            n = len(row)
            result.append([1.0 / n for _ in row])
            continue
        s = sum(exps)
        if s == 0.0 or math.isnan(s):
            n = len(row)
            result.append([1.0 / n for _ in row])
        else:
            result.append([e / s for e in exps])
    return result
