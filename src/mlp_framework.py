import torch
import torch.nn as nn
from typing import List

class MLPCustomFramework(nn.Module):
    def __init__(self, layers: List[nn.Module]):
        super().__init__()
        if not layers:
            raise ValueError("MLP requer ao menos uma camada")
        
        # Registra as camadas no grafo do PyTorch
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for layer in self.layers:
            out = layer(out)
        return out