"""Camadas do MLP com forward, backward e atualização de parâmetros."""
import math
import random

from typing import Callable, List, Optional

from .activations import relu, relu_derivative, softmax
from .linops import add_vector_to_rows, matmul, transpose


class DenseLayer:
    def __init__(self, in_dim: int, out_dim: int, weights: Optional[List[List[float]]] = None, bias: Optional[List[float]] = None, rng: Optional[random.Random] = None):
        self.in_dim = in_dim
        self.out_dim = out_dim
        if weights is None:
            # Inicialização He para camadas com ReLU: std = sqrt(2 / in_dim)
            rng = rng or random
            std = math.sqrt(2.0 / in_dim)
            self.weights = [[rng.gauss(0, std) for _ in range(
                out_dim)] for _ in range(in_dim)]
        else:
            self.weights = weights
        if bias is None:
            self.bias = [0.0 for _ in range(out_dim)]
        else:
            self.bias = bias
        # Cached values for backprop
        self.input: Optional[List[List[float]]] = None
        self.z: Optional[List[List[float]]] = None
        self.dW: Optional[List[List[float]]] = None
        self.db: Optional[List[float]] = None
        self.dX: Optional[List[List[float]]] = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        """Computa z = x @ W + b, onde x é (batch x in_dim) e W é (in_dim x out_dim).
        Guarda `input` e `z` para uso posterior.
        Retorna a matriz z (batch x out_dim).
        """
        if not x:
            return []
        if len(x[0]) != self.in_dim:
            raise ValueError("Dimensão de entrada incompatível para a camada")
        self.input = [row[:] for row in x]
        z = add_vector_to_rows(matmul(x, self.weights), self.bias)
        self.z = [row[:] for row in z]
        return self.z

    def backward(self, d_out: List[List[float]]) -> List[List[float]]:
        if self.input is None or self.z is None:
            raise RuntimeError("forward deve ser executado antes de backward")

        if not d_out or len(d_out[0]) != self.out_dim:
            raise ValueError("Dimensão do gradiente incompatível com a camada")

        input_t = transpose(self.input)
        self.dW = matmul(input_t, d_out)
        self.db = [sum(column) for column in transpose(d_out)]
        self.dX = matmul(d_out, transpose(self.weights))
        return [row[:] for row in self.dX]

    def update_params(self, learning_rate: float) -> None:
        if self.dW is None or self.db is None:
            return
        self.weights = [
            [weight - learning_rate * grad for weight,
                grad in zip(weight_row, grad_row)]
            for weight_row, grad_row in zip(self.weights, self.dW)
        ]
        self.bias = [bias_value - learning_rate *
                     grad for bias_value, grad in zip(self.bias, self.db)]


class ActivatedDenseLayer(DenseLayer):
    def __init__(self, in_dim: int, out_dim: int, weights: Optional[List[List[float]]] = None, bias: Optional[List[float]] = None, activation: Optional[Callable[[List[List[float]]], List[List[float]]]] = None, activation_derivative: Optional[Callable[[List[List[float]]], List[List[float]]]] = None, rng: Optional[random.Random] = None):
        super().__init__(in_dim, out_dim, weights=weights, bias=bias, rng=rng)
        self.activation = activation or relu
        self.activation_derivative = activation_derivative
        self.activated: Optional[List[List[float]]] = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        z = super().forward(x)
        if self.activation is not None:
            self.activated = self.activation(z)
            return self.activated
        return z

    def backward(self, d_out: List[List[float]]) -> List[List[float]]:
        if self.z is None:
            raise RuntimeError("forward deve ser executado antes de backward")

        if self.activation_derivative is not None:
            activation_grad = self.activation_derivative(self.z)
        elif self.activation is relu:
            activation_grad = relu_derivative(self.z)
        else:
            activation_grad = [[1.0 for _ in row] for row in self.z]

        grad_z = [
            [grad_value * deriv_value for grad_value,
                deriv_value in zip(grad_row, deriv_row)]
            for grad_row, deriv_row in zip(d_out, activation_grad)
        ]
        return super().backward(grad_z)


class SoftmaxLayer:
    """Camada que aplica softmax linha a linha; usada como camada de saída.

    Esta camada não possui pesos — recebe diretamente `z` e retorna probabilidades.
    Guarda `input` e `probs` para uso posterior.
    """

    def __init__(self, dim: int):
        self.in_dim = dim
        self.input = None
        self.probs = None
        self.dX: Optional[List[List[float]]] = None

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        if not x:
            return []
        if len(x[0]) != self.in_dim:
            raise ValueError(
                "Dimensão de entrada incompatível para SoftmaxLayer")
        self.input = [row[:] for row in x]
        self.probs = softmax(x)
        return self.probs

    def backward(self, d_out: List[List[float]]) -> List[List[float]]:
        if self.probs is None:
            raise RuntimeError("forward deve ser executado antes de backward")

        if len(d_out) != len(self.probs) or (d_out and len(d_out[0]) != len(self.probs[0])):
            raise ValueError(
                "Gradiente incompatível com a saída da SoftmaxLayer")

        d_logits: List[List[float]] = []
        for grad_row, prob_row in zip(d_out, self.probs):
            dot = sum(grad_value * prob_value for grad_value,
                      prob_value in zip(grad_row, prob_row))
            d_logits.append([prob_value * (grad_value - dot)
                            for grad_value, prob_value in zip(grad_row, prob_row)])
        self.dX = d_logits
        return [row[:] for row in d_logits]
