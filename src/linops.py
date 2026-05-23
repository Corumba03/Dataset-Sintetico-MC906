"""
Operações lineares mínimas para a Issue 1.

Funções operam sobre matrizes representadas como listas de linhas (list[list[float]]).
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
        raise ValueError("Tamanho do vetor não corresponde ao número de colunas da matriz")
    return [[mat[i][j] + vec[j] for j in range(cols)] for i in range(len(mat))]

def transpose(mat: List[List[float]]) -> List[List[float]]:
    """Transposta de uma matriz (m x n) -> (n x m)."""
    if not mat or not mat[0]:
        return []
    m = len(mat)
    n = len(mat[0])
    return [[mat[i][j] for i in range(m)] for j in range(n)]

def scalar_mul(mat: List[List[float]], scalar: float) -> List[List[float]]:
    """Multiplica todos os elementos por um escalar."""
    return [[v * scalar for v in row] for row in mat]

def elementwise_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Multiplicação elemento a elemento (mesmo shape)."""
    return [[a[i][j] * b[i][j] for j in range(len(a[i]))] for i in range(len(a))]

def mat_add(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    """Soma elemento a elemento."""
    return [[a[i][j] + b[i][j] for j in range(len(a[i]))] for i in range(len(a))]

def sum_cols(mat: List[List[float]]) -> List[float]:
    """Soma cada coluna — usado para calcular gradiente do bias."""
    if not mat:
        return []
    return [sum(mat[i][j] for i in range(len(mat))) for j in range(len(mat[0]))]

