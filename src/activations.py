"""Funções de ativação para a rede.

Implementações operam sobre matrizes (lista de linhas).
"""
from typing import List

def relu(x: List[List[float]]) -> List[List[float]]:
    """Aplica ReLU elemento a elemento: max(0, x)."""
    return [[v if v > 0.0 else 0.0 for v in row] for row in x]

def relu_derivative(x: List[List[float]]) -> List[List[float]]:
    """Derivada da ReLU com respeito a `x`: 1 se x>0, 0 caso contrário (inclui x==0 como 0).

    Retorna matriz de mesmas dimensões contendo 0/1.
    """
    return [[1.0 if v > 0.0 else 0.0 for v in row] for row in x]
