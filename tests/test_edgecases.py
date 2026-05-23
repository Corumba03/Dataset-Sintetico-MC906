"""Testes de edge cases para operações lineares, ativações e camadas.

Objetivo: cobrir entradas vazias, incompatibilidades de dimensão, valores extremos
e comportamentos esperados nas operações que formarão a base do backprop.
"""

import unittest
import math
from src.linops import matmul, add_vector_to_rows
from src.activations import relu, relu_derivative, softmax
from src.layers import DenseLayer, SoftmaxLayer, ActivatedDenseLayer


class TestEdgeCases(unittest.TestCase):
    def test_matmul_empty_raises(self):
        """Garante que `matmul` valida entradas vazias e lança `ValueError`."""
        with self.assertRaises(ValueError):
            matmul([], [[1]])
        with self.assertRaises(ValueError):
            matmul([[1]], [])

    def test_matmul_mismatched_inner_dim(self):
        """Garante que `matmul` detecta dimensão interna incompatível e lança erro."""
        with self.assertRaises(ValueError):
            matmul([[1, 2]], [[1], [2], [3]])

    def test_add_vector_mismatch(self):
        """Verifica que `add_vector_to_rows` valida tamanho do vetor-bias."""
        with self.assertRaises(ValueError):
            add_vector_to_rows([[1, 2]], [1])

    def test_relu_empty(self):
        """ReLU sobre lista vazia deve retornar lista vazia, sem erro."""
        self.assertEqual(relu([]), [])

    def test_relu_derivative_zeros(self):
        """Derivada em zeros deve ser 0 (por definição adotada aqui)."""
        self.assertEqual(relu_derivative([[0.0, 0.0]]), [[0.0, 0.0]])

    def test_softmax_empty_row(self):
        """Softmax em linha vazia retorna linha vazia (sem erro)."""
        self.assertEqual(softmax([[]]), [[]])

    def test_softmax_all_minus_inf(self):
        """Se todos os inputs forem -inf, softmax deve distribuir uniformemente as probabilidades."""
        row = [float('-inf'), float('-inf')]
        res = softmax([row])
        self.assertEqual(len(res), 1)
        self.assertAlmostEqual(res[0][0], 0.5, places=7)

    def test_dense_forward_empty_batch(self):
        """DenseLayer deve retornar lista vazia para batch vazio, sem crash."""
        layer = DenseLayer(2, 2, weights=[[1, 0], [0, 1]], bias=[0, 0])
        self.assertEqual(layer.forward([]), [])

    def test_dense_forward_dim_mismatch(self):
        """DenseLayer deve detectar mismatch entre dimensão esperada e input e lançar erro."""
        layer = DenseLayer(2, 2, weights=[[1, 0], [0, 1]], bias=[0, 0])
        with self.assertRaises(ValueError):
            layer.forward([[1.0]])

    def test_softmax_layer_dim_mismatch(self):
        """SoftmaxLayer deve validar dimensão de entrada e lançar `ValueError` em mismatch."""
        layer = SoftmaxLayer(dim=2)
        with self.assertRaises(ValueError):
            layer.forward([[1.0, 2.0, 3.0]])

    def test_activated_layer_identity_activation(self):
        """ActivatedDenseLayer com ativação identidade deve retornar exatamente o z calculado."""
        identity = lambda x: x
        layer = ActivatedDenseLayer(2, 2, weights=[[1, 0], [0, 1]], bias=[0, 0], activation=identity)
        out = layer.forward([[1.0, -1.0]])
        self.assertEqual(out, [[1.0, -1.0]])


if __name__ == '__main__':
    unittest.main()
