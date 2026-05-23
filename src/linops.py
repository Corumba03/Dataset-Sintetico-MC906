"""Operações lineares mínimas para o MLP.

Funções operam sobre matrizes representadas como listas de linhas.
"""
from typing import List


def matmul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Multiplicação matricial: (m x n) * (n x p) -> (m x p)."""
    if not a or not b:
        raise ValueError("Entradas vazias")
    m = len(a)
    n = len(a[0])
    p = len(b[0])
    if any(len(row) != n for row in a):
        raise ValueError("Matriz 'a' tem linhas de tamanhos inconsistentes")
    if any(len(row) != p for row in b):
        # This check ensures b is rectangular; actual check of inner dim below
        pass
    if len(b) != n:
        raise ValueError("Dimensões incompatíveis para multiplicação")
    result: List[List[float]] = [[0.0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for k in range(n):
            aik = a[i][k]
            if aik == 0.0:
                continue
            row_bk = b[k]
            res_i = result[i]
            for j in range(p):
                res_i[j] += aik * row_bk[j]
    return result


def add_vector_to_rows(mat: List[List[float]], vec: List[float]) -> List[List[float]]:
    """Adiciona o vetor `vec` a cada linha de `mat`. Vetor length deve igualar o número de colunas."""
    if not mat:
        return []
    cols = len(mat[0])
    if len(vec) != cols:
        raise ValueError(
            "Tamanho do vetor não corresponde ao número de colunas da matriz")
    return [[mat[i][j] + vec[j] for j in range(cols)] for i in range(len(mat))]


def transpose(mat: List[List[float]]) -> List[List[float]]:
    """Transpõe uma matriz."""
    if not mat:
        return []
    return [list(col) for col in zip(*mat)]
