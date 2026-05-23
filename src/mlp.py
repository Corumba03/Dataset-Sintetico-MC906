"""Modelo MLP simples que encadeia várias DenseLayer e executa forward mantendo caches por camada."""
from typing import List
from .layers import DenseLayer

class MLP:
    def __init__(self, layers: List[DenseLayer]):
        if not layers:
            raise ValueError("MLP requer ao menos uma camada")
        self.layers = layers

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out
