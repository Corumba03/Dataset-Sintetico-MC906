import unittest

from src.activations import relu
from src.datasets import make_toy_dataset
from src.layers import ActivatedDenseLayer, DenseLayer
from src.losses import categorical_cross_entropy, categorical_cross_entropy_gradient
from src.mlp import MLP


class TestBackpropAndTraining(unittest.TestCase):
    def test_dense_layer_backward_shapes_and_values(self):
        layer = DenseLayer(
            in_dim=2,
            out_dim=2,
            weights=[[1.0, 2.0], [3.0, 4.0]],
            bias=[0.0, 0.0],
        )
        x = [[1.0, 2.0], [3.0, 4.0]]
        layer.forward(x)

        d_out = [[1.0, 0.0], [0.0, 1.0]]
        d_x = layer.backward(d_out)

        self.assertEqual(layer.dW, [[1.0, 3.0], [2.0, 4.0]])
        self.assertEqual(layer.db, [1.0, 1.0])
        self.assertEqual(d_x, [[1.0, 3.0], [2.0, 4.0]])

    def test_categorical_cross_entropy_loss_and_gradient(self):
        y_true = [0]
        y_pred = [[0.8, 0.2]]

        loss = categorical_cross_entropy(y_true, y_pred, from_logits=False)
        grad = categorical_cross_entropy_gradient(
            y_true, y_pred, from_logits=False)

        self.assertAlmostEqual(loss, -__import__("math").log(0.8), places=7)
        self.assertAlmostEqual(grad[0][0], -1.25, places=7)
        self.assertAlmostEqual(grad[0][1], 0.0, places=7)

    def test_training_converges_on_moons(self):
        x_train, x_test, y_train, y_test = make_toy_dataset(
            kind="moons",
            n_samples=300,
            noise=0.2,
            test_size=0.2,
            random_state=42,
            normalize=True,
        )

        model = MLP(
            [
                DenseLayer(2, 8),
                ActivatedDenseLayer(8, 8, activation=relu),
                DenseLayer(8, 2),
            ]
        )

        history = model.fit(
            x_train,
            y_train,
            epochs=120,
            batch_size=16,
            learning_rate=0.1,
            shuffle=True,
            random_state=42,
            verbose=False,
        )
        metrics = model.evaluate(x_test, y_test)

        self.assertGreater(history["accuracy"][-1], 0.85)
        self.assertGreater(metrics["accuracy"], 0.8)
        self.assertLess(history["loss"][-1], history["loss"][0])


if __name__ == "__main__":
    unittest.main()
