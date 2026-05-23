"""Modelo MLP simples que encadeia várias DenseLayer e executa forward mantendo caches por camada."""
from typing import List
from .layers import DenseLayer
from .loss import cross_entropy, cross_entropy_gradient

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
    
    def backward(self, y_true: List[int], learning_rate: float) -> None:
        """
        Executa backprop completo usando o cache guardado no forward.
        Assume que forward() já foi chamado antes.
        """
        # Pega as probabilidades da última camada (saída do softmax)
        probs = self.layers[-1].probs

        # Gradiente inicial: derivada combinada Softmax + Cross-Entropy
        d_out = cross_entropy_gradient(probs, y_true)

        # Propaga de trás para frente — pula a SoftmaxLayer (sem pesos)
        for layer in reversed(self.layers[:-1]):
            d_out = layer.backward(d_out, learning_rate)
