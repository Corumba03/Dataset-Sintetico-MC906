"""Objetivo dos testes deste módulo:

- Validar o fluxo `MLP.forward` em uma rede de duas camadas e assegurar que cada camada mantém seus caches.
"""

import unittest
from src.layers import DenseLayer
from src.mlp import MLP


class TestMLP(unittest.TestCase):
    def test_mlp_forward_and_layer_caches(self):
        """Confirma que a saída final está correta para pesos conhecidos e que `input`/`z` são armazenados."""
        # Two-layer network with deterministic weights
        w1 = [[1.0, 0.0], [0.0, 1.0]]  # in_dim=2, out_dim=2
        b1 = [0.0, 0.0]
        l1 = DenseLayer(2,2,weights=w1,bias=b1)
        w2 = [[2.0],[3.0]]  # in_dim=2, out_dim=1
        b2 = [1.0]
        l2 = DenseLayer(2,1,weights=w2,bias=b2)
        model = MLP([l1,l2])
        x = [[1.0, 2.0]]
        out = model.forward(x)
        # l1: output = same as input -> [[1,2]]; l2: 1*2 + 2*3 + 1 = 9
        self.assertEqual(len(out),1)
        self.assertAlmostEqual(out[0][0], 9.0)
        # caches
        self.assertIsNotNone(l1.input)
        self.assertIsNotNone(l1.z)
        self.assertIsNotNone(l2.input)
        self.assertIsNotNone(l2.z)


if __name__ == '__main__':
    unittest.main()
