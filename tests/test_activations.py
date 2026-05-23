import unittest
from src.activations import relu, relu_derivative

class TestActivations(unittest.TestCase):
    def test_relu_basic(self):
        """ReLU zera valores negativos e preserva positivos."""
        x = [[1.0, -2.0, 0.0]]
        y = relu(x)
        self.assertEqual(y, [[1.0, 0.0, 0.0]])

    def test_relu_derivative_basic(self):
        """Derivada é 1 onde entrada > 0, caso contrário 0."""
        x = [[1.5, -0.1, 0.0]]
        dy = relu_derivative(x)
        self.assertEqual(dy, [[1.0, 0.0, 0.0]])

if __name__ == '__main__':
    unittest.main()
