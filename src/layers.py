"""Camada densa (fully-connected) com armazenamento de estado para backpropagation futuro.

Esta implementação guarda `input` e `z` (saída linear antes da ativação) no objeto.
"""
import math
from typing import List, Optional, Callable
import random
from .linops import matmul, add_vector_to_rows, transpose, scalar_mul, elementwise_mul, sum_cols, mat_add
from .activations import relu, relu_derivative
from .activations import softmax

class DenseLayer:
    def __init__(self, in_dim: int, out_dim: int, weights: Optional[List[List[float]]] = None, bias: Optional[List[float]] = None):
        self.in_dim = in_dim
        self.out_dim = out_dim
        if weights is None:
            # Inicialização simples e determinística o suficiente para testes (pequenas variações)
            # Aplicação do calculo usnaod o método de He para camadas com ReLU: std = sqrt(2 / in_dim)
            rng = random.Random()
            std = math.sqrt(2.0 / in_dim)
            self.weights = [[rng.gauss(0, std) for _ in range(out_dim)] for _ in range(in_dim)]
        else:
            self.weights = weights
        if bias is None:
            self.bias = [0.0 for _ in range(out_dim)]
        else:
            self.bias = bias
        # Cached values for backprop
        self.input: Optional[List[List[float]]] = None
        self.z: Optional[List[List[float]]] = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        """Computa z = x @ W + b, onde x é (batch x in_dim) e W é (in_dim x out_dim).
        Guarda `input` e `z` para uso posterior.
        Retorna a matriz z (batch x out_dim).
        """
        # Basic shape checks
        if not x:
            return []
        if len(x[0]) != self.in_dim:
            raise ValueError("Dimensão de entrada incompatível para a camada")
        self.input = x
        z = matmul(x, self.weights)
        z = add_vector_to_rows(z, self.bias)
        self.z = z
        return z
    
    def backward(self, d_out, learning_rate):
        """
        d_out: gradiente vindo da camada seguinte (batch x out_dim)
        Retorna d_input: gradiente para passar à camada anterior (batch x in_dim)
        """
        d_weights = matmul(transpose(self.input), d_out)
        d_bias    = sum_cols(d_out)
        d_input   = matmul(d_out, transpose(self.weights))

        self._last_dW = d_weights
        self._last_db = d_bias

        for i in range(self.in_dim):
            for j in range(self.out_dim):
                self.weights[i][j] -= learning_rate * d_weights[i][j]
        for j in range(self.out_dim):
            self.bias[j] -= learning_rate * d_bias[j]

        return d_input

class ActivatedDenseLayer(DenseLayer):
    def __init__(self, in_dim: int, 
                 out_dim: int, 
                 weights: Optional[List[List[float]]] = None, 
                 bias: Optional[List[float]] = None, 
                 activation: Optional[Callable[[List[List[float]]], List[List[float]]]] = None):
        super().__init__(in_dim, out_dim, weights=weights, bias=bias)
        self.activation = activation or relu
        self.activated: Optional[List[List[float]]] = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        z = super().forward(x)
        if self.activation:
            self.activated = self.activation(z)
            return self.activated
        return z
    
    def backward(self, d_out: List[List[float]], learning_rate: float) -> List[List[float]]:
        """
        Decide qual derivada usar com base na ativação escolhida no __init__.
        Atualmente suporta ReLU (padrão). Para adicionar uma nova ativação,
        basta incluir mais um elif aqui e sua derivada em activations.py.
        """
        if self.activation is relu:
            d_act = relu_derivative(self.z)
        else:
            raise ValueError(
                f"Ativação '{self.activation.__name__}' não tem derivada registrada no backward."
            )
        d_z = elementwise_mul(d_out, d_act)
        return super().backward(d_z, learning_rate)

class SoftmaxLayer:
    """Camada que aplica softmax linha a linha; usada como camada de saída.

    Esta camada não possui pesos — recebe diretamente `z` e retorna probabilidades.
    Guarda `input` e `probs` para uso posterior.
    """
    def __init__(self, dim: int):
        self.in_dim = dim
        self.input = None
        self.probs = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        if not x:
            return []
        if len(x[0]) != self.in_dim:
            raise ValueError("Dimensão de entrada incompatível para SoftmaxLayer")
        self.input = x
        self.probs = softmax(x)
        return self.probs