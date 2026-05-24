import torch
import torch.nn as nn
import math

class DenseLayerFramework(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        
        # Criação dos parâmetros
        self.weights = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias = nn.Parameter(torch.empty(out_dim))
        
        # Inicialização He (Kaiming)
        self.reset_parameters()

    def reset_parameters(self):
        # Inicialização He Normal
        nn.init.kaiming_normal_(self.weights, nonlinearity='relu')
        # Inicializa o bias com zeros
        nn.init.zeros_(self.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weights.t()) + self.bias


class ActivatedDenseLayerFramework(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, activation_fn=None):
        super().__init__()
        self.layer = DenseLayerFramework(in_dim, out_dim)
        # Se nenhuma ativação for passada, usa ReLU por padrão
        self.activation_fn = activation_fn if activation_fn is not None else nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.layer(x)
        return self.activation_fn(z)