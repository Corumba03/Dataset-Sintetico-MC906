"""Objetivo dos testes deste módulo:

- Verificar o comportamento da `DenseLayer.forward`, incluindo cálculo linear e cache de valores necessários para backprop.
"""

import unittest
from src.layers import DenseLayer


class TestDenseLayer(unittest.TestCase):
    def test_forward_with_known_weights(self):
        """Garante que `forward` calcula z = x @ W + b corretamente e armazena `input` e `z`.
        """
        # weights: in_dim=2, out_dim=2
        weights = [[1.0, 0.0], [0.0, 1.0]]  # identity-like mapping
        bias = [0.5, -0.5]
        layer = DenseLayer(in_dim=2, out_dim=2, weights=weights, bias=bias)
        x = [[1.0, 2.0]]  # batch size 1
        z = layer.forward(x)
        # z = x @ W + b -> [[1*1+2*0+0.5, 1*0+2*1-0.5]] = [[1.5, 1.5]]
        self.assertEqual(len(z), 1)
        self.assertAlmostEqual(z[0][0], 1.5)
        self.assertAlmostEqual(z[0][1], 1.5)
        # Cached values
        self.assertIsNotNone(layer.input)
        self.assertIsNotNone(layer.z)


if __name__ == '__main__':
    unittest.main()
