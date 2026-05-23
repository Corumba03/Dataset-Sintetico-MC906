"""Funções de loss para classificação multiclasse."""

from typing import List, Optional

import math

from .activations import softmax


def _to_one_hot(y_true: List[int], num_classes: int) -> List[List[float]]:
    labels = [int(value) for value in y_true]
    one_hot = [[0.0 for _ in range(num_classes)] for _ in labels]
    for row_index, label in enumerate(labels):
        one_hot[row_index][label] = 1.0
    return one_hot


def categorical_cross_entropy(y_true: List[int], y_pred: List[List[float]], from_logits: bool = False, epsilon: float = 1e-12) -> float:
    if from_logits:
        predictions = softmax(y_pred)
    else:
        predictions = y_pred

    if not predictions:
        raise ValueError("y_pred não pode ser vazio")

    clipped = [[min(max(value, epsilon), 1.0 - epsilon)
                for value in row] for row in predictions]
    one_hot = _to_one_hot(y_true, len(clipped[0]))
    total = 0.0
    for target_row, prediction_row in zip(one_hot, clipped):
        for target_value, prediction_value in zip(target_row, prediction_row):
            if target_value > 0.0:
                total += -target_value * math.log(prediction_value)
    return total / len(clipped)


def categorical_cross_entropy_gradient(y_true: List[int], y_pred: List[List[float]], from_logits: bool = False, epsilon: float = 1e-12) -> List[List[float]]:
    if not y_pred:
        raise ValueError("y_pred não pode ser vazio")

    one_hot = _to_one_hot(y_true, len(y_pred[0]))

    if from_logits:
        probabilities = softmax(y_pred)
        return [
            [(probability - target) / len(y_pred)
             for probability, target in zip(probability_row, target_row)]
            for probability_row, target_row in zip(probabilities, one_hot)
        ]

    clipped = [[min(max(value, epsilon), 1.0 - epsilon)
                for value in row] for row in y_pred]
    return [
        [-(target / value) / len(y_pred)
         for target, value in zip(target_row, prediction_row)]
        for target_row, prediction_row in zip(one_hot, clipped)
    ]


class CategoricalCrossEntropyLoss:
    """Wrapper orientado a objeto para a loss categórica."""

    def __init__(self, from_logits: bool = False, epsilon: float = 1e-12):
        self.from_logits = from_logits
        self.epsilon = epsilon
        self._last_predictions: Optional[List[List[float]]] = None
        self._last_targets: Optional[List[int]] = None

    def forward(self, y_pred: List[List[float]], y_true: List[int]) -> float:
        self._last_predictions = [row[:] for row in y_pred]
        self._last_targets = [int(value) for value in y_true]
        return categorical_cross_entropy(y_true, y_pred, from_logits=self.from_logits, epsilon=self.epsilon)

    def backward(self, y_pred: List[List[float]] | None = None, y_true: List[int] | None = None) -> List[List[float]]:
        if y_pred is None:
            if self._last_predictions is None:
                raise RuntimeError(
                    "forward deve ser executado antes de backward")
            y_pred = self._last_predictions
        if y_true is None:
            if self._last_targets is None:
                raise RuntimeError(
                    "forward deve ser executado antes de backward")
            y_true = self._last_targets
        return categorical_cross_entropy_gradient(y_true, y_pred, from_logits=self.from_logits, epsilon=self.epsilon)
