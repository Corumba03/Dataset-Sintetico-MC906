"""Funções de custo para a rede."""
import math
from typing import List

def cross_entropy(probs: List[List[float]], y_true: List[int]) -> float:
    """
    Calcula a cross-entropy média do batch.
    probs:  saída do softmax  (batch x n_classes)
    y_true: lista de classes corretas (batch,)
    """
    total = 0.0
    for i, row in enumerate(probs):
        p = max(row[y_true[i]], 1e-9)   # evita log(0)
        total += -math.log(p)
    return total / len(probs)


def cross_entropy_gradient(probs: List[List[float]], y_true: List[int]) -> List[List[float]]:
    """
    Gradiente combinado Softmax + Cross-Entropy.
    Resultado: probs - 1  (apenas na posição da classe correta)
    Shape de saída: (batch x n_classes)
    """
    n = len(probs)
    d_out = [row[:] for row in probs]          # copia as probabilidades
    for i in range(n):
        d_out[i][y_true[i]] -= 1.0             # subtrai 1 na classe correta
        d_out[i] = [v / n for v in d_out[i]]   # média pelo batch
    return d_out