"""Modelo MLP com forward, backward, treino e avaliação."""
from typing import Dict, List, Optional

import random

from .activations import softmax
from .layers import DenseLayer, SoftmaxLayer
from .losses import CategoricalCrossEntropyLoss, categorical_cross_entropy


class MLP:
    def __init__(self, layers: List[DenseLayer]):
        if not layers:
            raise ValueError("MLP requer ao menos uma camada")
        self.layers = layers
        self.history_: Dict[str, List[float]] = {"loss": [], "accuracy": []}

    def forward(self, x: List[List[float]]) -> List[List[float]]:
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, d_out: List[List[float]]) -> List[List[float]]:
        grad = d_out
        for layer in reversed(self.layers):
            if not hasattr(layer, "backward"):
                raise AttributeError(
                    "Todas as camadas devem implementar backward")
            grad = layer.backward(grad)
        return grad

    def _has_softmax_layer(self) -> bool:
        return isinstance(self.layers[-1], SoftmaxLayer)

    def _apply_updates(self, learning_rate: float) -> None:
        for layer in self.layers:
            if hasattr(layer, "update_params"):
                layer.update_params(learning_rate)

    def predict_proba(self, x: List[List[float]]) -> List[List[float]]:
        outputs = self.forward(x)
        if self._has_softmax_layer():
            return outputs
        return softmax(outputs)

    def predict(self, x: List[List[float]]) -> List[int]:
        probabilities = self.predict_proba(x)
        if not probabilities:
            return []
        return [max(range(len(row)), key=lambda index: row[index]) for row in probabilities]

    def evaluate(self, x: List[List[float]], y: List[int]) -> Dict[str, float]:
        if self._has_softmax_layer():
            probabilities = self.predict_proba(x)
            loss = categorical_cross_entropy(
                y, probabilities, from_logits=False)
        else:
            logits = self.forward(x)
            loss = categorical_cross_entropy(y, logits, from_logits=True)
        predictions = self.predict(x)
        correct = sum(int(pred == target)
                      for pred, target in zip(predictions, y))
        accuracy = float(correct / len(y)) if y else 0.0
        return {"loss": float(loss), "accuracy": accuracy}

    def fit(
        self,
        x: List[List[float]],
        y: List[int],
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.01,
        shuffle: bool = True,
        random_state: Optional[int] = 0,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        if not x:
            raise ValueError("X não pode ser vazio")
        if len(x) != len(y):
            raise ValueError("X e y devem ter o mesmo número de amostras")
        if batch_size <= 0:
            batch_size = len(x)

        use_softmax_layer = self._has_softmax_layer()
        loss_fn = CategoricalCrossEntropyLoss(
            from_logits=not use_softmax_layer)
        rng = random.Random(random_state)

        self.history_ = {"loss": [], "accuracy": []}

        for epoch in range(epochs):
            indices = list(range(len(x)))
            if shuffle:
                rng.shuffle(indices)

            epoch_loss = 0.0
            seen = 0

            for start in range(0, len(x), batch_size):
                batch_indices = indices[start:start + batch_size]
                batch_x = [x[index] for index in batch_indices]
                batch_y = [y[index] for index in batch_indices]

                outputs = self.forward(batch_x)
                batch_loss = loss_fn.forward(outputs, batch_y)
                gradient = loss_fn.backward(outputs, batch_y)
                self.backward(gradient)
                self._apply_updates(learning_rate)

                batch_count = len(batch_indices)
                epoch_loss += batch_loss * batch_count
                seen += batch_count

            train_metrics = self.evaluate(x, y)
            mean_loss = epoch_loss / max(seen, 1)
            self.history_["loss"].append(float(mean_loss))
            self.history_["accuracy"].append(float(train_metrics["accuracy"]))

            if verbose:
                print(
                    f"Epoch {epoch + 1}/{epochs} - loss: {mean_loss:.6f} - accuracy: {train_metrics['accuracy']:.4f}")

        return self.history_
