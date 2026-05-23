import unittest
from src.activations import softmax
from src.layers import SoftmaxLayer


class TestSoftmax(unittest.TestCase):
    def test_softmax_sums_to_one(self):
        """Softmax deve produzir vetores de probabilidade que somam ~1 por linha."""
        x = [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]]
        y = softmax(x)
        for row in y:
            self.assertAlmostEqual(sum(row), 1.0, places=7)

    def test_softmax_numerical_stability(self):
        """Softmax deve ser estável para entradas grandes (sem overflow)."""
        x = [[1000.0, 1001.0, 1002.0]]
        y = softmax(x)
        for row in y:
            self.assertAlmostEqual(sum(row), 1.0, places=7)
            # maior elemento tem maior prob
            self.assertGreater(row[2], row[1])

    def test_softmax_layer_forward(self):
        layer = SoftmaxLayer(dim=3)
        x = [[2.0, 1.0, 0.1]]
        probs = layer.forward(x)
        self.assertAlmostEqual(sum(probs[0]), 1.0, places=7)
        self.assertIsNotNone(layer.input)
        self.assertIsNotNone(layer.probs)

if __name__ == '__main__':
    unittest.main()
